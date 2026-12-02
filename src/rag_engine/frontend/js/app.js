import { api, getIdentityHeaders, setIdentity } from "/ui/js/api.js";
import {
  escapeHtml,
  renderAssistantChatBubble,
  renderBatchUploadResults,
  renderDashboardKpis,
  renderLibraryTable,
  renderSearchResults,
  renderSourceDrawerPages,
  renderVerificationReport,
} from "/ui/js/renderers.js";

const VIEW_META = {
  dashboard: ["System Dashboard", "Real-time vector health, indexed corpus metrics, and verification readiness"],
  upload: ["PDF Upload & Indexing", "Upload single or multiple PDFs with collections and access permissions"],
  library: ["Document Library", "Inspect processing status, browse pages, or delete registered documents"],
  search: ["Hybrid Search Explorer", "Compare Hybrid RRF, Dense semantic search, and BM25 exact matching"],
  chat: ["Grounded RAG Chat", "Ask questions grounded strictly in authorized documents with verification"],
  verify: ["Answer Verification", "Audit any answer claim-by-claim for groundedness and contradictions"],
};

let selectedFiles = [];
let libraryState = { limit: 10, offset: 0, collection: "", filename: "" };

const $ = (id) => document.getElementById(id);

function showAlert(message, isSuccess = false) {
  const banner = $("alert-banner");
  $("alert-message").textContent = message;
  banner.classList.toggle("success", isSuccess);
  banner.classList.remove("hidden");
}

function hideAlert() {
  $("alert-banner").classList.add("hidden");
}

function formatApiError(err) {
  const parts = [err.message || "Unexpected error"];
  if (err.errorCode) parts.unshift(`[${err.errorCode}]`);
  if (err.requestId) parts.push(`(Request ID: ${err.requestId})`);
  return parts.join(" ");
}

function switchView(viewName) {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === viewName);
  });
  document.querySelectorAll(".view").forEach((sec) => {
    sec.classList.toggle("active", sec.id === `view-${viewName}`);
  });
  const [title, subtitle] = VIEW_META[viewName] || ["VerifyRAG", ""];
  $("page-title").textContent = title;
  $("page-subtitle").textContent = subtitle;
  $("sidebar").classList.remove("open");

  if (viewName === "dashboard") loadDashboard();
  if (viewName === "library") loadLibrary();
}

async function loadDashboard() {
  const container = $("dashboard-kpis");
  container.innerHTML = `<div class="skeleton-card">Loading live telemetry...</div>`;
  try {
    const [appHealth, qdrantHealth, collectionStats, docsList] = await Promise.all([
      api.getHealth(),
      api.getQdrantHealth().catch((e) => ({ status: "error", detail: e.message })),
      api.getCollectionStats().catch(() => ({ collection_name: "unavailable", points_count: 0 })),
      api.listDocuments({ limit: 1, offset: 0 }).catch(() => ({ total: 0 })),
    ]);
    container.innerHTML = renderDashboardKpis({
      appHealth,
      qdrantHealth,
      collectionStats,
      docsList,
    });
  } catch (err) {
    showAlert(formatApiError(err));
  }
}

function updateSelectedFilesUI() {
  const list = $("selected-files-list");
  list.innerHTML = selectedFiles
    .map((f) => `<span class="badge badge-info">${escapeHtml(f.name)} (${Math.ceil(f.size / 1024)} KB)</span>`)
    .join("");
}

async function handleUploadSubmit(event) {
  event.preventDefault();
  hideAlert();
  if (selectedFiles.length === 0) {
    showAlert("Please select at least one PDF file to upload.");
    return;
  }

  const btn = $("upload-submit-btn");
  btn.disabled = true;
  btn.textContent = "Processing & Indexing...";
  $("upload-results").innerHTML = `<div class="skeleton-card">Extracting pages, chunking, and generating local embeddings...</div>`;

  try {
    const formData = new FormData();
    selectedFiles.forEach((f) => formData.append("files", f));
    formData.append("collection", $("upload-collection").value.trim() || "default");
    const roles = $("upload-roles").value.trim();
    const users = $("upload-users").value.trim();
    if (roles) formData.append("allowed_roles", roles);
    if (users) formData.append("allowed_users", users);

    const result = await api.indexBatch(formData);
    $("upload-results").innerHTML = renderBatchUploadResults(result);
    showAlert(`Batch finished: ${result.succeeded} indexed, ${result.duplicates} duplicate(s), ${result.failed} failed.`, result.failed === 0);
  } catch (err) {
    $("upload-results").innerHTML = "";
    showAlert(formatApiError(err));
  } finally {
    btn.disabled = false;
    btn.textContent = "Upload & Index into Qdrant";
  }
}

async function loadLibrary() {
  const container = $("library-container");
  container.innerHTML = `<div class="skeleton-card">Loading documents...</div>`;
  try {
    const data = await api.listDocuments(libraryState);
    container.innerHTML = renderLibraryTable(data);
    renderLibraryPagination(data);
  } catch (err) {
    container.innerHTML = "";
    showAlert(formatApiError(err));
  }
}

function renderLibraryPagination(data) {
  const bar = $("library-pagination");
  const start = data.total === 0 ? 0 : data.offset + 1;
  const end = data.offset + (data.documents?.length || 0);
  bar.innerHTML = `
    <span>Showing ${start}-${end} of ${data.total}</span>
    <div class="actions-row">
      <button id="lib-prev-btn" class="btn btn-secondary btn-sm" ${data.offset === 0 ? "disabled" : ""}>Previous</button>
      <button id="lib-next-btn" class="btn btn-secondary btn-sm" ${!data.has_more ? "disabled" : ""}>Next</button>
    </div>
  `;
  $("lib-prev-btn")?.addEventListener("click", () => {
    libraryState.offset = Math.max(0, libraryState.offset - libraryState.limit);
    loadLibrary();
  });
  $("lib-next-btn")?.addEventListener("click", () => {
    libraryState.offset += libraryState.limit;
    loadLibrary();
  });
}

async function handleSearchSubmit(event) {
  event.preventDefault();
  hideAlert();
  const mode = $("search-mode").value;
  const query = $("search-query").value.trim();
  const collection = $("search-collection").value.trim() || null;
  const filename = $("search-filename").value.trim() || null;
  const limit = Number($("search-limit").value) || 5;

  const btn = $("search-submit-btn");
  btn.disabled = true;
  $("search-results").innerHTML = `<div class="skeleton-card">Searching Qdrant and BM25 index...</div>`;

  try {
    const body = { query, limit };
    if (collection) body.collection = collection;
    if (filename) body.filename = filename;
    const data = await api.search(mode, body);
    $("search-results").innerHTML = renderSearchResults(mode, data);
  } catch (err) {
    $("search-results").innerHTML = "";
    showAlert(formatApiError(err));
  } finally {
    btn.disabled = false;
  }
}

async function handleChatSubmit(event) {
  event.preventDefault();
  hideAlert();
  const query = $("chat-query").value.trim();
  if (!query) return;

  const messages = $("chat-messages");
  messages.querySelector(".empty-state")?.remove();
  messages.insertAdjacentHTML("beforeend", `<div class="msg-user">${escapeHtml(query)}</div>`);

  const loaderId = `chat-loader-${Date.now()}`;
  messages.insertAdjacentHTML("beforeend", `<div id="${loaderId}" class="skeleton-card">Retrieving evidence, generating grounded answer, and verifying claims...</div>`);
  messages.scrollTop = messages.scrollHeight;

  const btn = $("chat-submit-btn");
  btn.disabled = true;
  $("chat-query").value = "";

  try {
    const body = { query, top_k: 5 };
    const col = $("chat-collection").value.trim();
    const docId = $("chat-document-id").value.trim();
    if (col) body.collection = col;
    if (docId) body.document_id = docId;

    const rag = await api.askRag(body);
    $(loaderId)?.remove();
    messages.insertAdjacentHTML("beforeend", renderAssistantChatBubble(rag));
  } catch (err) {
    $(loaderId)?.remove();
    showAlert(formatApiError(err));
  } finally {
    btn.disabled = false;
    messages.scrollTop = messages.scrollHeight;
  }
}

async function handleVerifySubmit(event) {
  event.preventDefault();
  hideAlert();
  const answer = $("verify-answer").value.trim();
  if (!answer) return;

  const btn = $("verify-submit-btn");
  btn.disabled = true;
  $("verify-result").innerHTML = `<div class="skeleton-card">Extracting claims and verifying against indexed sources...</div>`;

  try {
    const body = {
      answer,
      top_k: Number($("verify-topk").value) || 5,
    };
    const q = $("verify-query").value.trim();
    const col = $("verify-collection").value.trim();
    if (q) body.query = q;
    if (col) body.collection = col;

    const report = await api.verifyAnswer(body);
    $("verify-result").innerHTML = renderVerificationReport(report);
  } catch (err) {
    $("verify-result").innerHTML = "";
    showAlert(formatApiError(err));
  } finally {
    btn.disabled = false;
  }
}

async function openSourceDrawer(documentId, targetPage = 1, excerpt = "") {
  if (!documentId) return;
  hideAlert();
  $("drawer-backdrop").classList.remove("hidden");
  $("source-drawer").classList.remove("hidden");
  $("drawer-title").textContent = "Loading source document...";
  $("drawer-meta").textContent = "";
  $("drawer-pages").innerHTML = `<div class="skeleton-card">Extracting pages from stored PDF...</div>`;

  const rawLink = $("drawer-raw-pdf-link");
  // Raw PDF endpoint uses headers for ACLs when non-anonymous; only expose direct link when public/anonymous
  const headers = getIdentityHeaders();
  if (!headers["X-User-Roles"] && headers["X-User-Id"] === "anonymous") {
    rawLink.href = `/api/v1/documents/${encodeURIComponent(documentId)}/file`;
    rawLink.classList.remove("hidden");
  } else {
    rawLink.classList.add("hidden");
  }

  try {
    const docPages = await api.getDocumentPages(documentId);
    const rendered = renderSourceDrawerPages(docPages, targetPage, excerpt);
    $("drawer-title").textContent = docPages.filename;
    $("drawer-meta").textContent = rendered.meta;
    const hl = $("drawer-highlight");
    if (rendered.highlightHtml) {
      hl.innerHTML = rendered.highlightHtml;
      hl.classList.remove("hidden");
    } else {
      hl.classList.add("hidden");
    }
    $("drawer-pages").innerHTML = rendered.pagesHtml;
    document.getElementById(`drawer-page-${targetPage}`)?.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (err) {
    $("drawer-pages").innerHTML = `<div class="empty-state">${escapeHtml(formatApiError(err))}</div>`;
  }
}

function closeSourceDrawer() {
  $("drawer-backdrop").classList.add("hidden");
  $("source-drawer").classList.add("hidden");
}

function wireEvents() {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });
  document.querySelectorAll("[data-jump]").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.jump));
  });

  $("menu-toggle-btn").addEventListener("click", () => $("sidebar").classList.add("open"));
  $("close-sidebar-btn").addEventListener("click", () => $("sidebar").classList.remove("open"));
  $("alert-close-btn").addEventListener("click", hideAlert);

  $("apply-identity-btn").addEventListener("click", () => {
    setIdentity($("acl-user-id").value, $("acl-user-roles").value);
    showAlert(`Active ACL identity set to user='${$("acl-user-id").value || "anonymous"}'.`, true);
    loadDashboard();
    if ($("view-library").classList.contains("active")) loadLibrary();
  });

  $("refresh-dashboard-btn").addEventListener("click", loadDashboard);

  // Dropzone & Upload
  const dropzone = $("dropzone");
  const fileInput = $("pdf-file-input");
  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    selectedFiles = Array.from(e.dataTransfer.files);
    updateSelectedFilesUI();
  });
  fileInput.addEventListener("change", () => {
    selectedFiles = Array.from(fileInput.files);
    updateSelectedFilesUI();
  });
  $("clear-files-btn").addEventListener("click", () => {
    selectedFiles = [];
    fileInput.value = "";
    updateSelectedFilesUI();
  });
  $("upload-form").addEventListener("submit", handleUploadSubmit);

  // Library Filters
  $("refresh-library-btn").addEventListener("click", loadLibrary);
  $("library-filter-form").addEventListener("submit", (e) => {
    e.preventDefault();
    libraryState.collection = $("filter-collection").value.trim();
    libraryState.filename = $("filter-filename").value.trim();
    libraryState.offset = 0;
    loadLibrary();
  });
  $("reset-library-filters-btn").addEventListener("click", () => {
    $("filter-collection").value = "";
    $("filter-filename").value = "";
    libraryState = { limit: 10, offset: 0, collection: "", filename: "" };
    loadLibrary();
  });

  // Search, Chat, Verify
  $("search-form").addEventListener("submit", handleSearchSubmit);
  $("chat-form").addEventListener("submit", handleChatSubmit);
  $("clear-chat-btn").addEventListener("click", () => {
    $("chat-messages").innerHTML = `<div class="empty-state">Ask any question about your indexed PDFs.</div>`;
  });
  $("verify-form").addEventListener("submit", handleVerifySubmit);

  // Drawer close
  $("close-drawer-btn").addEventListener("click", closeSourceDrawer);
  $("drawer-backdrop").addEventListener("click", closeSourceDrawer);

  // Delegated dynamic actions (Source Viewer, Status Check, Delete Document)
  document.body.addEventListener("click", async (event) => {
    const sourceBtn = event.target.closest(".action-open-source, .action-view-doc");
    if (sourceBtn) {
      await openSourceDrawer(
        sourceBtn.dataset.docId,
        Number(sourceBtn.dataset.page || 1),
        sourceBtn.dataset.excerpt || ""
      );
      return;
    }

    const statusBtn = event.target.closest(".action-check-status");
    if (statusBtn) {
      const docId = statusBtn.dataset.docId;
      const cell = $(`status-cell-${docId}`);
      cell.innerHTML = `<span class="muted">Checking...</span>`;
      try {
        const st = await api.getDocumentStatus(docId);
        cell.innerHTML = `<span class="badge ${st.indexing_status === "indexed" ? "badge-success" : "badge-warning"}">${escapeHtml(st.indexing_status)} (${st.indexed_vectors}/${st.expected_chunks})</span>`;
      } catch (err) {
        cell.innerHTML = `<span class="badge badge-danger">Error</span>`;
        showAlert(formatApiError(err));
      }
      return;
    }

    const delBtn = event.target.closest(".action-delete-doc");
    if (delBtn) {
      const docId = delBtn.dataset.docId;
      const name = delBtn.dataset.filename;
      if (!confirm(`Delete "${name}" from Qdrant, disk, and registry?`)) return;
      try {
        const res = await api.deleteDocument(docId);
        showAlert(`Deleted "${res.filename}" (${res.deleted_vectors} vectors removed).`, true);
        loadLibrary();
        loadDashboard();
      } catch (err) {
        showAlert(formatApiError(err));
      }
    }
  });
}

wireEvents();
loadDashboard();
