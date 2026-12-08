import base64
import logging
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.logging_conf import request_id_var, setup_logging
from app.mcp_server import (
    DUMMYJSON_RECIPES_URL,
    DUMMYJSON_USERS_URL,
    MCP_SEARCH_TOOL_DEFINITIONS,
    execute_mcp_tool,
    get_commit_diff,
    get_deployment_timestamps,
    get_recent_commits,
)
from app.schemas import (
    AzureSyncResponse,
    ChatRequest,
    ChatResponse,
    IngestResponse,
    MCPConfirmRequest,
    MCPSearchResponse,
    OCRRequest,
    OCRResponse,
)
from app.services.azure_sync import AzureSyncError, AzureSyncService
from app.services.llm import (
    NO_DATA_MESSAGE,
    ContentFilterError,
    LLMClient,
    RateLimitExhaustedError,
)
from app.services.ocr import OCRError, OCRService
from app.services.pii_guard import SensitiveSecretError
from app.services.qdrant import QdrantService
from app.services.search import SearchClient

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    setup_logging(settings.log_level)
    app.state.llm = LLMClient(settings)  # one client per process, reused across requests
    app.state.search = SearchClient(settings)
    app.state.qdrant = QdrantService(settings)
    app.state.azure_sync = AzureSyncService(settings)
    app.state.ocr = OCRService(settings)
    yield


app = FastAPI(title="Azure AI service", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "https://azure-ai-frontend.icystone-8f1b97ad.southindia.azurecontainerapps.io",
    ],
    allow_origin_regex=r"^https://.*\.azurecontainerapps\.io$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID", "Retry-After"],
)


@app.middleware("http")
async def attach_request_id(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    token = request_id_var.set(req_id)
    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        log.info(
            "http_request",
            extra={
                "ctx": {
                    "method": request.method,
                    "path": request.url.path,
                    "status": response.status_code,
                }
            },
        )
        return response
    finally:
        request_id_var.reset(token)


def get_llm(request: Request) -> LLMClient:
    client: LLMClient = request.app.state.llm
    return client


def get_search(request: Request) -> SearchClient | None:
    search: SearchClient | None = getattr(request.app.state, "search", None)
    return search


def get_qdrant(request: Request) -> QdrantService:
    qdrant: QdrantService = request.app.state.qdrant
    return qdrant


def get_azure_sync(request: Request) -> AzureSyncService:
    sync: AzureSyncService = request.app.state.azure_sync
    return sync


def get_ocr(request: Request) -> OCRService:
    ocr: OCRService = request.app.state.ocr
    return ocr


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(
    req: ChatRequest,
    llm: Annotated[LLMClient, Depends(get_llm)],
    search: Annotated[SearchClient | None, Depends(get_search)] = None,
) -> ChatResponse:
    context: str | None = None
    if search is not None and search.is_configured:
        context = await search.search(req.message)
    result = await llm.chat(req.message, req.max_tokens, context=context)
    return ChatResponse(
        answer=result.text,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        retries=result.retries,
    )


@app.post("/qdrant/ingest", response_model=IngestResponse)
async def qdrant_ingest(
    qdrant: Annotated[QdrantService, Depends(get_qdrant)],
) -> IngestResponse:
    count = await qdrant.ingest_docs()
    return IngestResponse(
        status="ok",
        collection=getattr(qdrant, "collection_name", "docs_collection"),
        points_indexed=count,
    )


@app.post("/qdrant/chat", response_model=ChatResponse)
async def qdrant_chat(
    req: ChatRequest,
    llm: Annotated[LLMClient, Depends(get_llm)],
    qdrant: Annotated[QdrantService, Depends(get_qdrant)],
) -> ChatResponse:
    context = await qdrant.search(req.message)
    result = await llm.chat(req.message, req.max_tokens, context=context)
    return ChatResponse(
        answer=result.text,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        retries=result.retries,
    )


@app.post("/azure/sync", response_model=AzureSyncResponse)
async def azure_sync_docs(
    azure_sync: Annotated[AzureSyncService, Depends(get_azure_sync)],
) -> AzureSyncResponse:
    res = await azure_sync.sync_and_verify()
    return AzureSyncResponse(**res)


@app.post("/ocr/extract", response_model=OCRResponse)
async def ocr_extract(
    req: OCRRequest,
    ocr: Annotated[OCRService, Depends(get_ocr)],
    azure_sync: Annotated[AzureSyncService, Depends(get_azure_sync)],
) -> OCRResponse:
    res = await ocr.extract(
        filename=req.filename,
        content_type=req.content_type,
        content_base64=req.content_base64,
        engine=req.engine,
        save_to_docs=req.save_to_docs,
    )
    blob_path: str | None = None
    azure_indexed = False
    search_index: str | None = None

    if req.upload_to_azure:
        raw_b64 = req.content_base64.strip()
        if "," in raw_b64 and raw_b64.lower().startswith("data:"):
            raw_b64 = raw_b64.split(",", 1)[1].strip()
        raw_bytes = base64.b64decode(raw_b64)
        sync_res = await azure_sync.upload_and_index_ocr_document(
            filename=req.filename,
            raw_bytes=raw_bytes,
            content_type=req.content_type,
            extracted_text=str(res["extracted_text"]),
        )
        blob_path = sync_res.get("blob_path")
        azure_indexed = bool(sync_res.get("azure_indexed", False))
        search_index = sync_res.get("search_index")

    return OCRResponse(
        engine_used=str(res["engine_used"]),
        filename=str(res["filename"]),
        extracted_text=str(res["extracted_text"]),
        saved_path=res.get("saved_path"),
        blob_path=blob_path,
        azure_indexed=azure_indexed,
        search_index=search_index,
        pii_redacted=res.get("pii_redacted") or {},
    )


@app.get("/mcp/commits")
async def mcp_commits(limit: int = 10, branch: str = "HEAD") -> dict[str, object]:
    return {"commits": get_recent_commits(limit=limit, branch=branch)}


@app.get("/mcp/diff")
async def mcp_diff(target: str = "HEAD", stat_only: bool = False) -> dict[str, object]:
    return get_commit_diff(target=target, stat_only=stat_only)


@app.get("/mcp/deployments")
async def mcp_deployments(limit: int = 5) -> dict[str, object]:
    return await get_deployment_timestamps(limit=limit)


_pending_approvals: dict[str, dict[str, Any]] = {}


def _tool_source_url(tool_name: str) -> str:
    if tool_name == "search_users":
        return DUMMYJSON_USERS_URL
    if tool_name == "search_recipes":
        return DUMMYJSON_RECIPES_URL
    return ""


@app.post("/mcp/search", response_model=MCPSearchResponse)
async def mcp_auto_search(
    req: ChatRequest,
    llm: Annotated[LLMClient, Depends(get_llm)],
) -> MCPSearchResponse:
    selection = await llm.select_mcp_tool(req.message, MCP_SEARCH_TOOL_DEFINITIONS)
    if selection is None:
        return MCPSearchResponse(
            status="completed",
            selected_tool="none",
            source_url="",
            search_term="",
            total_found=0,
            answer=NO_DATA_MESSAGE,
            results=[],
            prompt_tokens=0,
            completion_tokens=0,
            retries=0,
        )

    tool_name, tool_args = selection
    if req.require_approval:
        approval_id = uuid.uuid4().hex[:12]
        _pending_approvals[approval_id] = {
            "message": req.message,
            "max_tokens": req.max_tokens,
            "tool_name": tool_name,
            "tool_args": dict(tool_args),
        }
        return MCPSearchResponse(
            status="pending_approval",
            approval_id=approval_id,
            selected_tool=tool_name,
            source_url=_tool_source_url(tool_name),
            search_term=str(tool_args.get("query", "")),
            proposed_arguments=dict(tool_args),
            total_found=0,
            answer=(
                f"Approval required before calling `{tool_name}` "
                f"with query='{tool_args.get('query', '')}'."
            ),
            results=[],
            prompt_tokens=0,
            completion_tokens=0,
            retries=0,
        )

    mcp_res = await execute_mcp_tool(tool_name, tool_args)
    context = str(mcp_res.get("context", ""))
    result = await llm.chat(req.message, req.max_tokens, context=context)
    return MCPSearchResponse(
        status="completed",
        selected_tool=str(mcp_res["selected_tool"]),
        source_url=str(mcp_res["source_url"]),
        search_term=str(mcp_res["search_term"]),
        total_found=int(mcp_res["total_found"]),
        answer=result.text,
        results=mcp_res["results"],
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        retries=result.retries,
    )


@app.post("/mcp/search/confirm", response_model=MCPSearchResponse)
async def mcp_confirm_search(
    req: MCPConfirmRequest,
    llm: Annotated[LLMClient, Depends(get_llm)],
) -> MCPSearchResponse:
    pending = _pending_approvals.pop(req.approval_id, None)
    if pending is None:
        raise HTTPException(
            status_code=404,
            detail="Approval request not found or already processed.",
        )

    tool_name = str(pending["tool_name"])
    tool_args: dict[str, Any] = dict(pending["tool_args"])
    if not req.approved:
        return MCPSearchResponse(
            status="rejected",
            approval_id=req.approval_id,
            selected_tool=tool_name,
            source_url=_tool_source_url(tool_name),
            search_term=str(tool_args.get("query", "")),
            total_found=0,
            answer="Tool execution rejected by user.",
            results=[],
            prompt_tokens=0,
            completion_tokens=0,
            retries=0,
        )

    if req.edited_query is not None:
        tool_args["query"] = req.edited_query

    mcp_res = await execute_mcp_tool(tool_name, tool_args)
    context = str(mcp_res.get("context", ""))
    result = await llm.chat(
        str(pending["message"]),
        int(pending["max_tokens"]),
        context=context,
    )
    return MCPSearchResponse(
        status="completed",
        approval_id=req.approval_id,
        selected_tool=str(mcp_res["selected_tool"]),
        source_url=str(mcp_res["source_url"]),
        search_term=str(mcp_res["search_term"]),
        total_found=int(mcp_res["total_found"]),
        answer=result.text,
        results=mcp_res["results"],
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        retries=result.retries,
    )


@app.exception_handler(AzureSyncError)
async def azure_sync_failed(_: Request, exc: AzureSyncError) -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content={"error": "azure_sync_error", "detail": str(exc)},
    )


@app.exception_handler(OCRError)
async def ocr_failed(_: Request, exc: OCRError) -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content={"error": "ocr_error", "detail": str(exc)},
    )


@app.exception_handler(SensitiveSecretError)
async def sensitive_secret_blocked(_: Request, exc: SensitiveSecretError) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={
            "error": "sensitive_secret_blocked",
            "detail": str(exc),
            "categories": exc.categories,
        },
    )


@app.exception_handler(RateLimitExhaustedError)
async def rate_limited(_: Request, exc: RateLimitExhaustedError) -> JSONResponse:
    headers = {"Retry-After": str(int(exc.retry_after_s))} if exc.retry_after_s else {}
    return JSONResponse(
        status_code=429,
        content={"error": "rate_limited", "detail": "Upstream model is busy, retry later."},
        headers=headers,
    )


@app.exception_handler(ContentFilterError)
async def filtered(_: Request, exc: ContentFilterError) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={"error": "content_filtered", "detail": "Request blocked by content policy."},
    )
