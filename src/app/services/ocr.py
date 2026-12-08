"""OCR service supporting both Azure OpenAI Vision and Azure AI Document Intelligence."""

import asyncio
import base64
import logging
import re
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Literal

import httpx
from openai import AsyncAzureOpenAI

from app.config import Settings
from app.services.pii_guard import redact_text

log = logging.getLogger(__name__)

OCREngine = Literal["auto", "vision", "document_intelligence"]

_VISION_OCR_PROMPT = (
    "Extract all visible text, tables, and key fields from this image accurately. "
    "Preserve structure using clean Markdown where helpful. Return only the extracted text."
)


class OCRError(Exception):
    """Raised when OCR configuration, input decoding, or extraction fails."""


def _strip_data_url_prefix(raw_b64: str) -> str:
    cleaned = raw_b64.strip()
    if "," in cleaned and cleaned.lower().startswith("data:"):
        return cleaned.split(",", 1)[1].strip()
    return cleaned


def _save_extracted_text(docs_dir: str | Path, filename: str, text: str) -> str:
    root = Path(docs_dir)
    root.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(filename).stem).strip("_") or "ocr_doc"
    out_path = root / f"{stem}.ocr.md"
    out_path.write_text(text, encoding="utf-8")
    return str(out_path)


class OCRService:
    """Extracts text from images/PDFs via Azure AI Document Intelligence or Azure OpenAI Vision."""

    def __init__(
        self,
        settings: Settings,
        http_client: httpx.AsyncClient | None = None,
        completions: Any | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._s = settings
        self._http = http_client or httpx.AsyncClient(timeout=settings.llm_timeout_s)
        self._completions = completions
        self._sleep = sleep

    @property
    def is_doc_intel_configured(self) -> bool:
        return bool(
            self._s.azure_doc_intel_endpoint
            and self._s.azure_doc_intel_api_key
            and self._s.azure_doc_intel_api_key.get_secret_value().strip()
        )

    def _get_vision_completions(self) -> Any:
        if self._completions is None:
            sdk = AsyncAzureOpenAI(
                azure_endpoint=self._s.azure_openai_endpoint,
                api_key=self._s.azure_openai_api_key.get_secret_value(),
                api_version=self._s.azure_openai_api_version,
                max_retries=1,
                timeout=self._s.llm_timeout_s,
            )
            self._completions = sdk.chat.completions
        return self._completions

    async def extract_with_vision(self, clean_b64: str, content_type: str) -> str:
        """Extract text from an image using Azure OpenAI Vision."""
        if content_type == "application/pdf":
            raise OCRError(
                "Azure OpenAI Vision supports images (PNG/JPEG/WebP). "
                "For PDF files, configure AZURE_DOC_INTEL_ENDPOINT and AZURE_DOC_INTEL_API_KEY "
                "to use Azure AI Document Intelligence."
            )
        completions = self._get_vision_completions()
        resp = await completions.create(
            model=self._s.azure_openai_deployment,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": _VISION_OCR_PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{content_type};base64,{clean_b64}"},
                        },
                    ],
                }
            ],
            max_completion_tokens=2000,
        )
        return str(resp.choices[0].message.content or "").strip()

    async def extract_with_document_intelligence(self, clean_b64: str) -> str:
        """Extract text/Markdown from images or multi-page PDFs via Azure Document Intelligence."""
        if (
            not self.is_doc_intel_configured
            or not self._s.azure_doc_intel_endpoint
            or not self._s.azure_doc_intel_api_key
        ):
            raise OCRError(
                "Azure AI Document Intelligence is not configured. "
                "Set AZURE_DOC_INTEL_ENDPOINT and AZURE_DOC_INTEL_API_KEY in .env."
            )

        endpoint = self._s.azure_doc_intel_endpoint.rstrip("/")
        model = self._s.azure_doc_intel_model
        api_key = self._s.azure_doc_intel_api_key.get_secret_value()
        headers = {
            "Ocp-Apim-Subscription-Key": api_key,
            "Content-Type": "application/json",
        }

        analyze_url = f"{endpoint}/documentintelligence/documentModels/{model}:analyze"
        start_resp = await self._http.post(
            analyze_url,
            params={"api-version": "2024-11-30", "outputContentFormat": "markdown"},
            headers=headers,
            json={"base64Source": clean_b64},
        )
        if start_resp.status_code not in (200, 202):
            raise OCRError(
                f"Document Intelligence error ({start_resp.status_code}): {start_resp.text}"
            )

        if start_resp.status_code == 200:
            result_data: dict[str, Any] = start_resp.json()
            analyze_result = result_data.get("analyzeResult")
            if isinstance(analyze_result, dict):
                return str(analyze_result.get("content") or "").strip()
            return ""

        op_url = start_resp.headers.get("operation-location") or start_resp.headers.get(
            "Operation-Location"
        )
        if not op_url:
            raise OCRError("Document Intelligence did not return an Operation-Location header.")

        for _ in range(30):
            poll_resp = await self._http.get(
                op_url,
                headers={"Ocp-Apim-Subscription-Key": api_key},
            )
            poll_resp.raise_for_status()
            poll_data: dict[str, Any] = poll_resp.json()
            status = str(poll_data.get("status", "")).lower()
            if status == "succeeded":
                analyze_result = poll_data.get("analyzeResult")
                if isinstance(analyze_result, dict):
                    return str(analyze_result.get("content") or "").strip()
                return ""
            if status == "failed":
                raise OCRError(f"Document Intelligence analysis failed: {poll_data}")
            await self._sleep(1.0)

        raise OCRError("Document Intelligence analysis timed out.")

    async def extract(
        self,
        *,
        filename: str,
        content_type: str,
        content_base64: str,
        engine: OCREngine = "auto",
        save_to_docs: bool = False,
    ) -> dict[str, Any]:
        """Run OCR using the requested or auto-selected engine and optionally save to `docs/`."""
        clean_b64 = _strip_data_url_prefix(content_base64)
        try:
            base64.b64decode(clean_b64, validate=True)
        except Exception as exc:
            raise OCRError("Invalid base64 payload provided for OCR.") from exc

        is_pdf = content_type == "application/pdf" or filename.lower().endswith(".pdf")
        if engine == "document_intelligence":
            chosen = "document_intelligence"
        elif engine == "vision":
            chosen = "vision"
        else:
            chosen = (
                "document_intelligence" if (is_pdf or self.is_doc_intel_configured) else "vision"
            )

        if chosen == "document_intelligence":
            extracted = await self.extract_with_document_intelligence(clean_b64)
        else:
            extracted = await self.extract_with_vision(clean_b64, content_type)

        redaction = redact_text(extracted, block_secrets=True)
        extracted = redaction.text

        saved_path: str | None = None
        if save_to_docs and extracted:
            saved_path = _save_extracted_text(self._s.docs_dir, filename, extracted)

        log.info(
            "ocr_extract_completed",
            extra={
                "ctx": {
                    "engine": chosen,
                    "filename": filename,
                    "chars": len(extracted),
                    "saved": saved_path is not None,
                    "pii_redacted": redaction.counts,
                }
            },
        )
        return {
            "engine_used": chosen,
            "filename": filename,
            "extracted_text": extracted,
            "saved_path": saved_path,
            "pii_redacted": redaction.counts,
        }
