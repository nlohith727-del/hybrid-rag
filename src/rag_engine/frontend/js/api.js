/**
 * Modular REST API client for the Enterprise Hybrid RAG & Verification Engine.
 */

const state = {
  userId: "anonymous",
  roles: "",
};

export function setIdentity(userId, roles) {
  state.userId = (userId || "").trim() || "anonymous";
  state.roles = (roles || "").trim();
}

export function getIdentityHeaders() {
  const headers = { "X-User-Id": state.userId };
  if (state.roles) {
    headers["X-User-Roles"] = state.roles;
  }
  return headers;
}

async function request(path, options = {}) {
  const headers = {
    ...getIdentityHeaders(),
    ...(options.headers || {}),
  };

  const response = await fetch(path, {
    ...options,
    headers,
  });

  const contentType = response.headers.get("content-type") || "";
  const isJson = contentType.includes("application/json");
  const payload = isJson ? await response.json() : await response.text();

  if (!response.ok) {
    const reqId = response.headers.get("X-Request-ID") || payload?.request_id || "";
    const code = payload?.error_code || `HTTP_${response.status}`;
    const detail =
      typeof payload === "object" && payload !== null
        ? payload.detail || JSON.stringify(payload)
        : String(payload);
    const err = new Error(detail || `Request failed (${response.status})`);
    err.status = response.status;
    err.errorCode = code;
    err.requestId = reqId;
    throw err;
  }

  return payload;
}

export const api = {
  getHealth: () => request("/api/v1/health"),
  getQdrantHealth: () => request("/api/v1/health/qdrant"),
  getCollectionStats: () => request("/api/v1/vectors/collection"),

  indexBatch: (formData) =>
    request("/api/v1/documents/index-batch", {
      method: "POST",
      body: formData,
    }),

  listDocuments: ({ collection = "", filename = "", limit = 10, offset = 0 } = {}) => {
    const params = new URLSearchParams({
      limit: String(limit),
      offset: String(offset),
    });
    if (collection) params.set("collection", collection);
    if (filename) params.set("filename", filename);
    return request(`/api/v1/documents?${params.toString()}`);
  },

  getDocumentStatus: (documentId) =>
    request(`/api/v1/documents/${encodeURIComponent(documentId)}/status`),

  getDocumentPages: (documentId) =>
    request(`/api/v1/documents/${encodeURIComponent(documentId)}/pages`),

  deleteDocument: (documentId) =>
    request(`/api/v1/documents/${encodeURIComponent(documentId)}`, {
      method: "DELETE",
    }),

  search: (mode, body) => {
    const paths = {
      hybrid: "/api/v1/vectors/hybrid-search",
      dense: "/api/v1/vectors/search",
      bm25: "/api/v1/vectors/bm25-search",
    };
    return request(paths[mode] || paths.hybrid, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  },

  askRag: (body) =>
    request("/api/v1/rag/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),

  verifyAnswer: (body) =>
    request("/api/v1/verify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
};
