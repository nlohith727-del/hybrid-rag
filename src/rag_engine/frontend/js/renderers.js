/**
 * Pure, XSS-safe DOM rendering helpers for all views and components.
 */

export function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function statusBadge(status) {
  const map = {
    ok: ["badge-success", "Healthy"],
    green: ["badge-success", "Green"],
    indexed: ["badge-success", "Indexed"],
    verified: ["badge-success", "Verified"],
    partially_verified: ["badge-warning", "Partially Verified"],
    partial: ["badge-warning", "Partial"],
    duplicate: ["badge-warning", "Duplicate"],
    pending: ["badge-info", "Pending"],
    insufficient_evidence: ["badge-warning", "Insufficient Evidence"],
    unverified: ["badge-danger", "Unverified"],
    contradicted: ["badge-danger", "Contradicted"],
    failed: ["badge-danger", "Failed"],
  };
  const [cls, label] = map[String(status).toLowerCase()] || ["badge-info", status];
  return `<span class="badge ${cls}">${escapeHtml(label)}</span>`;
}

export function renderDashboardKpis({ appHealth, qdrantHealth, collectionStats, docsList }) {
  const qdrantOk = qdrantHealth?.status === "ok";
  return `
    <div class="kpi-card">
      <div class="kpi-label">API Service</div>
      <div class="kpi-value">${statusBadge(appHealth?.status || "failed")}</div>
      <div class="kpi-sub">v${escapeHtml(appHealth?.version || "0.1.0")} (${escapeHtml(appHealth?.environment || "-")})</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Qdrant Vector DB</div>
      <div class="kpi-value">${qdrantOk ? statusBadge("ok") : statusBadge("failed")}</div>
      <div class="kpi-sub">${escapeHtml(collectionStats?.collection_name || "-")} &middot; ${escapeHtml(collectionStats?.vector_size ?? 384)}d ${escapeHtml(collectionStats?.distance || "Cosine")}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Authorized Documents</div>
      <div class="kpi-value">${escapeHtml(docsList?.total ?? 0)}</div>
      <div class="kpi-sub">Visible to current user identity</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Indexed Vector Chunks</div>
      <div class="kpi-value">${escapeHtml(collectionStats?.points_count ?? 0)}</div>
      <div class="kpi-sub">Status: ${escapeHtml(collectionStats?.status || "not_created")}</div>
    </div>
  `;
}

export function renderBatchUploadResults(batch) {
  const rows = (batch.results || [])
    .map(
      (item) => `
      <div class="result-card">
        <div class="result-header">
          <strong>${escapeHtml(item.filename)}</strong>
          ${statusBadge(item.status)}
        </div>
        <div class="muted">
          ${item.document_id ? `Document ID: <code>${escapeHtml(item.document_id)}</code> &middot; ` : ""}
          Collection: <code>${escapeHtml(item.collection)}</code>
          ${item.page_count ? ` &middot; ${escapeHtml(item.page_count)} pages` : ""}
          ${item.indexed_vectors ? ` &middot; ${escapeHtml(item.indexed_vectors)} vectors indexed` : ""}
        </div>
        ${item.detail ? `<div class="muted" style="margin-top:0.35rem">${escapeHtml(item.detail)}</div>` : ""}
      </div>
    `
    )
    .join("");

  return `
    <div class="result-card">
      <strong>Batch Complete:</strong> ${escapeHtml(batch.succeeded)} indexed, ${escapeHtml(batch.duplicates)} duplicate(s), ${escapeHtml(batch.failed)} failed.
    </div>
    ${rows}
  `;
}

export function renderLibraryTable(data) {
  if (!data.documents || data.documents.length === 0) {
    return `<div class="empty-state">No accessible documents found. Upload PDFs or adjust your filters / ACL identity.</div>`;
  }

  const rows = data.documents
    .map(
      (doc) => `
      <tr data-doc-id="${escapeHtml(doc.document_id)}">
        <td>
          <strong>${escapeHtml(doc.filename)}</strong><br/>
          <code title="${escapeHtml(doc.document_id)}">${escapeHtml(doc.document_id.slice(0, 8))}...</code>
        </td>
        <td><span class="badge badge-info">${escapeHtml(doc.collection)}</span></td>
        <td>${escapeHtml(doc.page_count)} pages / ${escapeHtml(doc.chunk_count)} chunks</td>
        <td><code>${escapeHtml((doc.allowed_roles || []).join(", "))}</code></td>
        <td class="doc-status-cell" id="status-cell-${escapeHtml(doc.document_id)}">
          <button class="btn btn-secondary btn-sm action-check-status" data-doc-id="${escapeHtml(doc.document_id)}">Check Status</button>
        </td>
        <td>
          <div class="actions-row">
            <button class="btn btn-secondary btn-sm action-view-doc" data-doc-id="${escapeHtml(doc.document_id)}">View Pages</button>
            <button class="btn btn-danger btn-sm action-delete-doc" data-doc-id="${escapeHtml(doc.document_id)}" data-filename="${escapeHtml(doc.filename)}">Delete</button>
          </div>
        </td>
      </tr>
    `
    )
    .join("");

  return `
    <table>
      <thead>
        <tr>
          <th>Document</th>
          <th>Collection</th>
          <th>Size</th>
          <th>Allowed Roles</th>
          <th>Indexing Status</th>
          <th>Actions</th>
        </tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>
  `;
}

export function renderSearchResults(mode, data) {
  const hits = data.results || [];
  if (hits.length === 0) {
    return `<div class="empty-state">No matching passages found for "${escapeHtml(data.query)}".</div>`;
  }

  return hits
    .map((hit, idx) => {
      const scoreBadge =
        mode === "hybrid"
          ? `<span class="badge badge-info">RRF ${hit.rrf_score.toFixed(4)}</span>`
          : `<span class="badge badge-info">Score ${hit.score.toFixed(4)}</span>`;
      const detailChips = [
        hit.dense_rank ? `Dense #${hit.dense_rank} (${hit.dense_score.toFixed(3)})` : null,
        hit.bm25_rank ? `BM25 #${hit.bm25_rank} (${hit.bm25_score.toFixed(2)})` : null,
        ...(hit.matched_terms || []).map((t) => `term:${t}`),
      ].filter(Boolean);

      return `
        <div class="result-card">
          <div class="result-header">
            <div>
              <strong>#${idx + 1} ${escapeHtml(hit.filename)}</strong>
              <span class="muted"> &middot; Page ${escapeHtml(hit.page_number)} &middot; Collection: <code>${escapeHtml(hit.collection || "default")}</code></span>
            </div>
            <div class="actions-row">
              ${scoreBadge}
              <button class="btn btn-secondary btn-sm action-open-source"
                data-doc-id="${escapeHtml(hit.document_id)}"
                data-page="${escapeHtml(hit.page_number)}"
                data-excerpt="${escapeHtml(hit.text)}">
                View Source (p.${escapeHtml(hit.page_number)})
              </button>
            </div>
          </div>
          <div class="result-text">${escapeHtml(hit.text)}</div>
          ${detailChips.length ? `<div class="chip-row">${detailChips.map((c) => `<code>${escapeHtml(c)}</code>`).join("")}</div>` : ""}
        </div>
      `;
    })
    .join("");
}

function renderClaimGroup(title, claims, cssClass) {
  if (!claims || claims.length === 0) return "";
  const items = claims
    .map(
      (c) => `
      <div class="claim-item ${cssClass}">
        <div><strong>${escapeHtml(c.claim)}</strong> <span class="muted">(confidence: ${Math.round(c.confidence * 100)}%)</span></div>
        <div class="muted">${escapeHtml(c.reason)}</div>
        ${
          c.source_document
            ? `<div style="margin-top:0.35rem">
                <button class="citation-chip action-open-source"
                  data-doc-id="${escapeHtml(c.document_id || "")}"
                  data-page="${escapeHtml(c.page_number || 1)}"
                  data-excerpt="${escapeHtml(c.evidence || "")}">
                  ${escapeHtml(c.source_document)} &middot; Page ${escapeHtml(c.page_number)}
                </button>
              </div>`
            : ""
        }
      </div>
    `
    )
    .join("");
  return `<div style="margin-top:0.65rem"><div class="mini-label">${escapeHtml(title)} (${claims.length})</div>${items}</div>`;
}

export function renderVerificationReport(report) {
  if (!report) return "";
  const pct = Math.round((report.overall_confidence || 0) * 100);
  const fillColor =
    report.verification_status === "verified"
      ? "var(--success)"
      : report.verification_status === "contradicted"
      ? "var(--danger)"
      : "var(--warning)";

  return `
    <div class="verification-box">
      <div class="result-header">
        <strong>Verification Report</strong>
        <div class="actions-row">
          ${statusBadge(report.verification_status)}
          <span class="muted">Confidence: <strong>${pct}%</strong></span>
        </div>
      </div>
      <div class="confidence-bar">
        <div class="confidence-fill" style="width:${pct}%; background:${fillColor}"></div>
      </div>
      <div class="muted">${escapeHtml(report.summary)}</div>
      ${renderClaimGroup("Contradictions", report.contradictions, "contradicted")}
      ${renderClaimGroup("Supported Claims", report.supported_claims, "supported")}
      ${renderClaimGroup("Uncertain / Incomplete", report.uncertain_claims, "uncertain")}
      ${renderClaimGroup("Unsupported Claims", report.unsupported_claims, "unsupported")}
    </div>
  `;
}

export function renderAssistantChatBubble(rag) {
  const citationsHtml = (rag.citations || [])
    .map(
      (cit) => `
      <button class="citation-chip action-open-source"
        data-doc-id="${escapeHtml(cit.document_id)}"
        data-page="${escapeHtml(cit.page_number)}"
        data-excerpt="${escapeHtml(cit.excerpt)}">
        [Source ${escapeHtml(cit.source_index)}] ${escapeHtml(cit.filename)} &middot; p.${escapeHtml(cit.page_number)}
      </button>
    `
    )
    .join("");

  return `
    <div class="msg-assistant">
      <div class="result-header">
        <strong>Answer</strong>
        ${rag.answered ? statusBadge("verified") : statusBadge("insufficient_evidence")}
      </div>
      <div class="result-text">${escapeHtml(rag.answer)}</div>
      ${rag.abstention_reason ? `<div class="muted" style="margin-top:0.4rem">${escapeHtml(rag.abstention_reason)}</div>` : ""}
      ${citationsHtml ? `<div class="chip-row">${citationsHtml}</div>` : ""}
      ${renderVerificationReport(rag.verification)}
    </div>
  `;
}

export function renderSourceDrawerPages(docPages, targetPage, excerpt) {
  const pagesHtml = (docPages.pages || [])
    .map((p) => {
      const isTarget = Number(targetPage) === p.page_number;
      return `
        <div class="page-block ${isTarget ? "target-page" : ""}" id="drawer-page-${p.page_number}">
          <div class="page-block-header">
            <span>Page ${escapeHtml(p.page_number)} of ${escapeHtml(docPages.page_count)}</span>
            <span>${escapeHtml(p.char_count)} chars</span>
          </div>
          <div class="page-block-text">${escapeHtml(p.text)}</div>
        </div>
      `;
    })
    .join("");

  return {
    meta: `Collection: ${docPages.collection} · ${docPages.page_count} page(s) · ID: ${docPages.document_id}`,
    highlightHtml: excerpt
      ? `<div class="mini-label">Cited / Matched Passage (Page ${escapeHtml(targetPage || 1)})</div><div>${escapeHtml(excerpt)}</div>`
      : "",
    pagesHtml,
  };
}
