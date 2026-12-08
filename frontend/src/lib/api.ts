export type ChatMode = "azure" | "qdrant" | "mcp";

export interface ChatResponse {
  status?: "completed" | "pending_approval" | "rejected";
  approval_id?: string | null;
  answer: string;
  prompt_tokens: number;
  completion_tokens: number;
  retries: number;
  requestId?: string;
  selected_tool?: string;
  source_url?: string;
  search_term?: string;
}

export interface IngestResponse {
  status: string;
  collection: string;
  points_indexed: number;
}

export interface AzureSyncResponse {
  status: string;
  storage_container: string;
  blobs_uploaded: string[];
  search_index: string;
  documents_indexed: number;
  verified_search_hits: number;
}

export type OCREngine = "auto" | "vision" | "document_intelligence";

export interface OCRResponse {
  engine_used: string;
  filename: string;
  extracted_text: string;
  saved_path?: string | null;
  blob_path?: string | null;
  azure_indexed?: boolean;
  search_index?: string | null;
  pii_redacted?: Record<string, number>;
}

const API_BASE = (
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"
).replace(/\/+$/, "");

export function getApiBaseUrl(): string {
  return API_BASE;
}

export async function checkHealth(): Promise<boolean> {
  try {
    const res = await fetch(`${API_BASE}/health`, { cache: "no-store" });
    return res.ok;
  } catch {
    return false;
  }
}

export async function sendChatMessage(
  message: string,
  mode: ChatMode,
  maxTokens: number,
  requireApproval = false
): Promise<ChatResponse> {
  const endpoint =
    mode === "qdrant" ? "/qdrant/chat" : mode === "mcp" ? "/mcp/search" : "/chat";
  const res = await fetch(`${API_BASE}${endpoint}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      message,
      max_tokens: maxTokens,
      require_approval: mode === "mcp" ? requireApproval : false,
    }),
  });

  const requestId = res.headers.get("X-Request-ID") ?? undefined;

  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const errBody = await res.json();
      if (errBody?.detail) {
        detail = typeof errBody.detail === "string"
          ? errBody.detail
          : JSON.stringify(errBody.detail);
      }
    } catch {
      // keep fallback detail
    }
    throw new Error(detail);
  }

  const data: ChatResponse = await res.json();
  return { ...data, requestId };
}

export async function confirmMcpSearch(
  approvalId: string,
  approved: boolean,
  editedQuery?: string
): Promise<ChatResponse> {
  const res = await fetch(`${API_BASE}/mcp/search/confirm`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      approval_id: approvalId,
      approved,
      edited_query: editedQuery,
    }),
  });

  const requestId = res.headers.get("X-Request-ID") ?? undefined;
  if (!res.ok) {
    let detail = `Confirmation failed (${res.status})`;
    try {
      const errBody = await res.json();
      if (errBody?.detail) detail = String(errBody.detail);
    } catch {
      // ignore
    }
    throw new Error(detail);
  }

  const data: ChatResponse = await res.json();
  return { ...data, requestId };
}

export async function triggerQdrantIngest(): Promise<IngestResponse> {
  const res = await fetch(`${API_BASE}/qdrant/ingest`, { method: "POST" });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `Qdrant ingest failed (${res.status})`);
  }
  return res.json();
}

export async function triggerAzureSync(): Promise<AzureSyncResponse> {
  const res = await fetch(`${API_BASE}/azure/sync`, { method: "POST" });
  if (!res.ok) {
    let detail = `Azure sync failed (${res.status})`;
    try {
      const errBody = await res.json();
      if (errBody?.detail) detail = String(errBody.detail);
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  return res.json();
}

export async function extractOcrFromFile(
  file: File,
  engine: OCREngine = "auto",
  saveToDocs = false,
  uploadToAzure = true
): Promise<OCRResponse> {
  const dataUrl = await new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error("Failed to read file"));
    reader.readAsDataURL(file);
  });

  const res = await fetch(`${API_BASE}/ocr/extract`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      filename: file.name,
      content_type: file.type || "image/png",
      content_base64: dataUrl,
      engine,
      save_to_docs: saveToDocs,
      upload_to_azure: uploadToAzure,
    }),
  });

  if (!res.ok) {
    let detail = `OCR failed (${res.status})`;
    try {
      const errBody = await res.json();
      if (errBody?.detail) detail = String(errBody.detail);
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  return res.json();
}
