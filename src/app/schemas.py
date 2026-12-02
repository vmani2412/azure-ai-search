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
