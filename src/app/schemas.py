from typing import Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=8000)
    max_tokens: int = Field(default=1000, ge=1, le=4096)
    require_approval: bool = False


class ChatResponse(BaseModel):
    answer: str
    prompt_tokens: int
    completion_tokens: int
    retries: int = 0


class IngestResponse(BaseModel):
    status: str
    collection: str
    points_indexed: int


class AzureSyncResponse(BaseModel):
    status: str
    storage_container: str
    blobs_uploaded: list[str]
    search_index: str
    documents_indexed: int
    verified_search_hits: int


class MCPSearchResponse(BaseModel):
    status: str = "completed"
    approval_id: str | None = None
    selected_tool: str
    source_url: str
    search_term: str
    proposed_arguments: dict[str, object] | None = None
    total_found: int
    answer: str
    results: list[dict[str, object]]
    prompt_tokens: int
    completion_tokens: int
    retries: int = 0


class MCPConfirmRequest(BaseModel):
    approval_id: str = Field(..., min_length=1)
    approved: bool
    edited_query: str | None = None


class OCRRequest(BaseModel):
    filename: str = Field(default="document.png", min_length=1, max_length=255)
    content_type: str = Field(default="image/png", min_length=3, max_length=100)
    content_base64: str = Field(..., min_length=4)
    engine: Literal["auto", "vision", "document_intelligence"] = "auto"
    save_to_docs: bool = False
    upload_to_azure: bool = True


class OCRResponse(BaseModel):
    engine_used: str
    filename: str
    extracted_text: str
    saved_path: str | None = None
    blob_path: str | None = None
    azure_indexed: bool = False
    search_index: str | None = None
    pii_redacted: dict[str, int] = Field(default_factory=dict)
