import json
import logging

from httpx import ASGITransport, AsyncClient, MockTransport, Request, Response

from app.logging_conf import JsonFormatter, request_id_var, setup_logging
from app.main import app, get_azure_sync, get_llm, get_ocr, get_qdrant, get_search
from app.mcp_server import (
    MCP_SEARCH_TOOL_DEFINITIONS,
    execute_mcp_tool,
    get_commit_diff,
    get_deployment_timestamps,
    get_recent_commits,
    mcp,
)
from app.services.azure_sync import AzureSyncError
from app.services.llm import (
    ContentFilterError,
    LLMClient,
    LLMResult,
    RateLimitExhaustedError,
)


class StubLLM:
    def __init__(self, outcome: LLMResult | Exception) -> None:
        self.outcome = outcome
        self.last_context: str | None = None

    async def chat(
        self,
        message: str,
        max_tokens: int = 1000,
        context: str | None = None,
    ) -> LLMResult:
        self.last_context = context
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


class StubSearch:
    def __init__(self, result: str, configured: bool = True) -> None:
        self.result = result
        self.is_configured = configured

    async def search(self, query: str) -> str:
        return self.result


class StubQdrant:
    def __init__(self, search_result: str = "", count: int = 3) -> None:
        self.search_result = search_result
        self.count = count

    async def ingest_docs(self) -> int:
        return self.count

    async def search(self, query: str) -> str:
        return self.search_result


async def test_health_endpoint() -> None:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        resp = await ac.get("/health", headers={"X-Request-ID": "req-123"})
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}
    assert resp.headers["X-Request-ID"] == "req-123"


async def test_chat_endpoint_success() -> None:
    stub = StubLLM(LLMResult(text="hello world", prompt_tokens=4, completion_tokens=6, retries=1))
    app.dependency_overrides[get_llm] = lambda: stub  # type: ignore[return-value]
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
            resp = await ac.post("/chat", json={"message": "hi", "max_tokens": 100})
        assert resp.status_code == 200
        assert resp.json() == {
            "answer": "hello world",
            "prompt_tokens": 4,
            "completion_tokens": 6,
            "retries": 1,
        }
        assert "X-Request-ID" in resp.headers
    finally:
        app.dependency_overrides.clear()


async def test_chat_endpoint_with_search_context() -> None:
    stub_llm = StubLLM(
        LLMResult(text="grounded answer", prompt_tokens=10, completion_tokens=5, retries=0)
    )
    stub_search = StubSearch("[Source: doc.txt]\ngrounded fact")
    app.dependency_overrides[get_llm] = lambda: stub_llm  # type: ignore[return-value]
    app.dependency_overrides[get_search] = lambda: stub_search  # type: ignore[return-value]
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
            resp = await ac.post("/chat", json={"message": "question"})
        assert resp.status_code == 200
        assert resp.json()["answer"] == "grounded answer"
        assert stub_llm.last_context == "[Source: doc.txt]\ngrounded fact"
    finally:
        app.dependency_overrides.clear()


async def test_qdrant_ingest_and_chat_endpoints() -> None:
    stub_llm = StubLLM(
        LLMResult(text="Nike costs 2500", prompt_tokens=20, completion_tokens=8, retries=0)
    )
    stub_qdrant = StubQdrant("[Source: products.json]\nname: Nike Running Shoes\nprice: 2500", 3)
    app.dependency_overrides[get_llm] = lambda: stub_llm  # type: ignore[return-value]
    app.dependency_overrides[get_qdrant] = lambda: stub_qdrant  # type: ignore[return-value]
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
            ing = await ac.post("/qdrant/ingest")
            assert ing.status_code == 200
            assert ing.json()["points_indexed"] == 3

            chat_resp = await ac.post("/qdrant/chat", json={"message": "Nike price?"})
            assert chat_resp.status_code == 200
            assert chat_resp.json()["answer"] == "Nike costs 2500"
            assert "Nike Running Shoes" in (stub_llm.last_context or "")
    finally:
        app.dependency_overrides.clear()


async def test_azure_sync_endpoint() -> None:
    class StubAzureSync:
        async def sync_and_verify(self) -> dict[str, object]:
            return {
                "status": "ok",
                "storage_container": "product",
                "blobs_uploaded": ["products.json", "sproduct.json"],
                "search_index": "search-1794318221652",
                "documents_indexed": 33,
                "verified_search_hits": 33,
            }

    app.dependency_overrides[get_azure_sync] = lambda: StubAzureSync()  # type: ignore[return-value]
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
            resp = await ac.post("/azure/sync")
            assert resp.status_code == 200
            assert resp.json()["documents_indexed"] == 33
    finally:
        app.dependency_overrides.clear()


async def test_azure_sync_error_returns_400() -> None:
    class FailingSync:
        async def sync_and_verify(self) -> dict[str, object]:
            raise AzureSyncError("Need admin key")

    app.dependency_overrides[get_azure_sync] = lambda: FailingSync()  # type: ignore[return-value]
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
            resp = await ac.post("/azure/sync")
            assert resp.status_code == 400
            assert resp.json()["error"] == "azure_sync_error"
    finally:
        app.dependency_overrides.clear()


async def test_chat_rate_limited_returns_429() -> None:
    stub = StubLLM(RateLimitExhaustedError(retry_after_s=5.0))
    app.dependency_overrides[get_llm] = lambda: stub  # type: ignore[return-value]
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
            resp = await ac.post("/chat", json={"message": "hi"})
        assert resp.status_code == 429
        assert resp.headers.get("Retry-After") == "5"
        assert resp.json()["error"] == "rate_limited"
    finally:
        app.dependency_overrides.clear()


async def test_chat_content_filtered_returns_422() -> None:
    stub = StubLLM(ContentFilterError({"hate": {"filtered": True}}))
    app.dependency_overrides[get_llm] = lambda: stub  # type: ignore[return-value]
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
            resp = await ac.post("/chat", json={"message": "bad"})
        assert resp.status_code == 422
        assert resp.json()["error"] == "content_filtered"
    finally:
        app.dependency_overrides.clear()


def test_json_formatter_includes_request_id() -> None:
    setup_logging("INFO")
    token = request_id_var.set("trace-abc")
    try:
        record = logging.LogRecord(
            name="app.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="hello_event",
            args=(),
            exc_info=None,
        )
        record.ctx = {"k": "v"}
        formatted = JsonFormatter().format(record)
        data = json.loads(formatted)
        assert data["msg"] == "hello_event"
        assert data["request_id"] == "trace-abc"
        assert data["ctx"] == {"k": "v"}
    finally:
        request_id_var.reset(token)
    assert LLMClient is not None


async def test_mcp_git_and_deployment_tools() -> None:
    commits = get_recent_commits(limit=3)
    assert len(commits) >= 1
    assert "sha" in commits[0]
    assert "timestamp" in commits[0]

    diff_stat = get_commit_diff(target="HEAD", stat_only=True)
    assert diff_stat["target"] == "HEAD"
    assert diff_stat["stat"] != ""

    diff_full = get_commit_diff(target="HEAD", stat_only=False)
    assert "diff" in diff_full

    def gh_handler(_: Request) -> Response:
        return Response(
            200,
            json={
                "workflow_runs": [
                    {
                        "id": 101,
                        "name": "CI/CD Pipeline",
                        "head_branch": "main",
                        "head_sha": "b5cf119abcdef",
                        "status": "completed",
                        "conclusion": "success",
                        "run_started_at": "2026-11-14T10:00:00Z",
                        "updated_at": "2026-11-14T10:02:00Z",
                        "html_url": "https://github.com/vmani2412/azure-ai-search/actions/runs/101",
                    }
                ]
            },
        )

    async with AsyncClient(transport=MockTransport(gh_handler)) as gh_client:
        deployments = await get_deployment_timestamps(limit=2, http_client=gh_client)
        assert deployments["latest_deployment_timestamp"] == "2026-11-14T10:02:00Z"
        assert len(deployments["ci_cd_workflow_runs"]) == 1

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        c_resp = await ac.get("/mcp/commits?limit=2")
        assert c_resp.status_code == 200
        assert len(c_resp.json()["commits"]) >= 1

        d_resp = await ac.get("/mcp/diff?target=HEAD&stat_only=true")
        assert d_resp.status_code == 200
        assert d_resp.json()["target"] == "HEAD"

    assert mcp is not None


async def test_mcp_tool_description_selection_and_execution() -> None:
    def dummy_handler(request: Request) -> Response:
        url = str(request.url)
        if "/users" in url:
            return Response(
                200,
                json={
                    "users": [
                        {
                            "id": 1,
                            "firstName": "Emily",
                            "lastName": "Johnson",
                            "age": 28,
                            "email": "emily.johnson@x.dummyjson.com",
                            "company": {
                                "name": "Dooley, Kozey and Cronin",
                                "title": "Sales Manager",
                            },
                            "address": {"city": "Phoenix", "country": "United States"},
                        }
                    ]
                },
            )
        if "/recipes" in url:
            return Response(
                200,
                json={
                    "recipes": [
                        {
                            "id": 1,
                            "name": "Classic Margherita Pizza",
                            "cuisine": "Italian",
                            "difficulty": "Easy",
                            "caloriesPerServing": 300,
                            "ingredients": ["Pizza dough", "Tomato sauce", "Mozzarella"],
                        }
                    ]
                },
            )
        return Response(404)

    tool_names = [t["function"]["name"] for t in MCP_SEARCH_TOOL_DEFINITIONS]
    assert tool_names == ["search_users", "search_recipes"]

    async with AsyncClient(transport=MockTransport(dummy_handler)) as mock_client:
        u_res = await execute_mcp_tool("search_users", {"query": "Emily"}, http_client=mock_client)
        assert u_res["selected_tool"] == "search_users"
        assert u_res["source_url"] == "https://dummyjson.com/users"
        assert u_res["total_found"] == 1
        assert "Emily Johnson" in u_res["context"]

        r_res = await execute_mcp_tool(
            "search_recipes", {"query": "Pizza"}, http_client=mock_client
        )
        assert r_res["selected_tool"] == "search_recipes"
        assert r_res["source_url"] == "https://dummyjson.com/recipes"
        assert r_res["total_found"] == 1
        assert "Classic Margherita Pizza" in r_res["context"]

    class NoToolLLM(StubLLM):
        async def select_mcp_tool(
            self, message: str, tools: list[dict[str, object]]
        ) -> tuple[str, dict[str, object]] | None:
            return None

    app.dependency_overrides[get_llm] = lambda: NoToolLLM(
        LLMResult(text="unused", prompt_tokens=0, completion_tokens=0, retries=0)
    )  # type: ignore[return-value]
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
            resp = await ac.post("/mcp/search", json={"message": "unrelated question"})
            assert resp.status_code == 200
            assert resp.json()["selected_tool"] == "none"
            assert resp.json()["answer"] == "Requested data is not available."
    finally:
        app.dependency_overrides.clear()


async def test_mcp_hitl_approve_and_reject_flow() -> None:
    class ToolSelectingLLM(StubLLM):
        async def select_mcp_tool(
            self, message: str, tools: list[dict[str, object]]
        ) -> tuple[str, dict[str, object]] | None:
            return "search_users", {"query": "Emily", "limit": 3}

    app.dependency_overrides[get_llm] = lambda: ToolSelectingLLM(
        LLMResult(
            text="Emily's email is emily@example.com",
            prompt_tokens=15,
            completion_tokens=8,
            retries=0,
        )
    )  # type: ignore[return-value]
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
            # 1. Request with require_approval=True pauses and returns approval_id
            plan_resp = await ac.post(
                "/mcp/search",
                json={"message": "Find Emily's email", "require_approval": True},
            )
            assert plan_resp.status_code == 200
            plan = plan_resp.json()
            assert plan["status"] == "pending_approval"
            assert plan["selected_tool"] == "search_users"
            assert plan["source_url"] == "https://dummyjson.com/users"
            approval_id = plan["approval_id"]
            assert approval_id

            # 2. Rejecting cancels execution cleanly
            rej_resp = await ac.post(
                "/mcp/search/confirm",
                json={"approval_id": approval_id, "approved": False},
            )
            assert rej_resp.status_code == 200
            assert rej_resp.json()["status"] == "rejected"
            assert "rejected" in rej_resp.json()["answer"].lower()

            # 3. Re-confirming the same approval_id returns 404
            missing_resp = await ac.post(
                "/mcp/search/confirm",
                json={"approval_id": approval_id, "approved": True},
            )
            assert missing_resp.status_code == 404
    finally:
        app.dependency_overrides.clear()


async def test_ocr_extract_endpoint() -> None:
    class StubOCR:
        async def extract(self, **kwargs: object) -> dict[str, object]:
            return {
                "engine_used": "vision",
                "filename": "receipt.png",
                "extracted_text": "Total: $25.00",
                "saved_path": None,
            }

    class StubAzureOCR:
        async def upload_and_index_ocr_document(self, **kwargs: object) -> dict[str, object]:
            return {
                "blob_path": "product/ocr/receipt.png",
                "azure_indexed": True,
                "search_index": "search-1794318221652",
            }

    app.dependency_overrides[get_ocr] = lambda: StubOCR()  # type: ignore[return-value]
    app.dependency_overrides[get_azure_sync] = lambda: StubAzureOCR()  # type: ignore[return-value]
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
            resp = await ac.post(
                "/ocr/extract",
                json={
                    "filename": "receipt.png",
                    "content_type": "image/png",
                    "content_base64": "ZmFrZQ==",
                    "engine": "vision",
                    "upload_to_azure": True,
                },
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["engine_used"] == "vision"
            assert data["extracted_text"] == "Total: $25.00"
            assert data["blob_path"] == "product/ocr/receipt.png"
            assert data["azure_indexed"] is True
    finally:
        app.dependency_overrides.clear()
