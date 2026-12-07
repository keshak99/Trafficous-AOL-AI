/* =====================================================================
   Trafficous — Front-end JavaScript
   ===================================================================== */

const API = "";          // same origin

/* ---- State ---- */
let sessionId   = null;
let imageW = 0, imageH = 0;
let nodes  = [];   // { id, x, y, label, confidence }
let edges  = [];   // { id, source, target, ... }
let scale  = 1.0;

let reviewMode = "add";   // "add" | "del"
let graphSelectFirst = null;  // first node id selected in graph-build step
let riskEdgeMap = {};     // edgeId → { risk_level, risk_label, color }
let reportText  = "";

/* ---- Image (shown in canvases) ---- */
let bgImage = null;   // HTMLImageElement

/* =========================================================== */
/*  HELPERS                                                     */
/* =========================================================== */

function toast(msg, type = "") {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.className = `toast ${type}`;
  el.classList.remove("hidden");
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.add("hidden"), 3000);
}

function showPanel(n) {
  for (let i = 1; i <= 5; i++) {
    document.getElementById(`panel-${i}`).classList.toggle("hidden", i !== n);
  }
  document.querySelectorAll(".step").forEach(btn => {
    const s = +btn.dataset.step;
    btn.classList.toggle("active", s === n);
    btn.classList.toggle("done",   s < n);
  });
}

async function apiFetch(path, opts = {}) {
  const r = await fetch(API + path, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  if (!r.ok) {
    const err = await r.json().catch(() => ({ error: r.statusText }));
    throw new Error(err.error || r.statusText);
  }
  return r.json();
}

/* =========================================================== */
/*  CANVAS HELPERS                                              */
/* =========================================================== */

const NODE_R  = 10;
const COLORS  = { "4-way": "#3b82f6", "3-way": "#8b5cf6" };
const RISK_C  = { 0: "#22c55e", 1: "#f59e0b", 2: "#ef4444" };

function resizeCanvas(canvas, w, h) {
  canvas.width  = w;
  canvas.height = h;
}

function drawBackground(ctx, w, h) {
  ctx.clearRect(0, 0, w, h);
  if (bgImage) {
    ctx.drawImage(bgImage, 0, 0, w, h);
  } else {
    ctx.fillStyle = "#1e293b";
    ctx.fillRect(0, 0, w, h);
  }
}

function drawNodes(ctx, nodeList) {
  nodeList.forEach(n => {
    ctx.beginPath();
    ctx.arc(n.x, n.y, NODE_R, 0, Math.PI * 2);
    ctx.fillStyle = COLORS[n.label] || "#888";
    ctx.fill();
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.fillStyle = "#fff";
    ctx.font = "bold 10px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(n.id, n.x, n.y);
  });
}

function drawEdges(ctx, edgeList, nodeMap, colorFn) {
  edgeList.forEach(e => {
    const a = nodeMap[e.source];
    const b = nodeMap[e.target];
    if (!a || !b) return;
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.strokeStyle = colorFn ? colorFn(e) : "#94a3b8";
    ctx.lineWidth   = 3;
    ctx.stroke();

    // Label: load ratio if available
    if (e.load_ratio !== undefined) {
      const mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2;
      ctx.fillStyle = "#fff";
      ctx.font = "11px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(e.load_ratio.toFixed(2), mx, my - 8);
    }
  });
}

function nodeMap() {
  const m = {};
  nodes.forEach(n => m[n.id] = n);
  return m;
}

function canvasXY(canvas, event) {
  const rect = canvas.getBoundingClientRect();
  const scaleX = canvas.width  / rect.width;
  const scaleY = canvas.height / rect.height;
  return {
    x: (event.clientX - rect.left) * scaleX,
    y: (event.clientY - rect.top)  * scaleY,
  };
}

function hitNode(x, y) {
  return nodes.find(n => Math.hypot(n.x - x, n.y - y) < NODE_R + 4) || null;
}

/* =========================================================== */
/*  STEP 1 — UPLOAD                                            */
/* =========================================================== */

const uploadZone  = document.getElementById("uploadZone");
const fileInput   = document.getElementById("fileInput");
const previewImg  = document.getElementById("previewImg");
const previewWrap = document.getElementById("previewWrap");
const previewInfo = document.getElementById("previewInfo");
const uploadBtn   = document.getElementById("uploadBtn");

uploadZone.addEventListener("dragover", e => { e.preventDefault(); uploadZone.classList.add("drag"); });
uploadZone.addEventListener("dragleave", () => uploadZone.classList.remove("drag"));
uploadZone.addEventListener("drop", e => {
  e.preventDefault();
  uploadZone.classList.remove("drag");
  if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
});
uploadZone.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => fileInput.files[0] && handleFile(fileInput.files[0]));

function handleFile(file) {
  const url = URL.createObjectURL(file);
  previewImg.onload = () => {
    imageW = previewImg.naturalWidth;
    imageH = previewImg.naturalHeight;
    previewInfo.textContent = `${imageW} × ${imageH} px`;
    previewWrap.classList.remove("hidden");
    uploadBtn.disabled = false;

    bgImage = new Image();
    bgImage.src = url;
  };
  previewImg.src = url;
}

uploadBtn.addEventListener("click", async () => {
  const file = fileInput.files[0];
  if (!file) return;

  scale = parseFloat(document.getElementById("scaleInput").value) || 1.0;
  uploadBtn.disabled = true;
  uploadBtn.textContent = "Uploading…";

  const fd = new FormData();
  fd.append("image", file);
  if (sessionId) fd.append("session_id", sessionId);
  fd.append("scale", scale);

  try {
    const r = await fetch(API + "/api/upload", { method: "POST", body: fd });
    const data = await r.json();
    sessionId = data.session_id;
    imageW    = data.width;
    imageH    = data.height;
    toast("Gambar berhasil diupload", "success");
    showPanel(2);
  } catch (e) {
    toast("Upload gagal: " + e.message, "error");
  } finally {
    uploadBtn.disabled = false;
    uploadBtn.textContent = "Upload & Lanjutkan →";
  }
});

/* =========================================================== */
/*  STEP 2 — DETECT                                            */
/* =========================================================== */

document.getElementById("scanBtn").addEventListener("click", async () => {
  const btn    = document.getElementById("scanBtn");
  const status = document.getElementById("scanStatus");
  btn.disabled = true;
  status.innerHTML = '<span class="spinner"></span> Memindai…';

  try {
    const data = await apiFetch("/api/scan", {
      method: "POST",
      body: JSON.stringify({ session_id: sessionId }),
    });

    nodes = data.nodes;
    document.getElementById("detectBadge").textContent =
      `✅ ${data.count} persimpangan terdeteksi`;
    document.getElementById("detectResult").classList.remove("hidden");
    status.textContent = "";
    toast(`${data.count} persimpangan ditemukan`, "success");
  } catch (e) {
    status.textContent = "Error: " + e.message;
    toast(e.message, "error");
  } finally {
    btn.disabled = false;
  }
});

document.getElementById("goReviewBtn").addEventListener("click", () => {
  showPanel(3);
  renderReview();
});

/* =========================================================== */
/*  STEP 3 — REVIEW NODES                                      */
/* =========================================================== */

const reviewCanvas = document.getElementById("reviewCanvas");
const reviewCtx    = reviewCanvas.getContext("2d");

function renderReview() {
  if (imageW && imageH) resizeCanvas(reviewCanvas, imageW, imageH);
  drawBackground(reviewCtx, reviewCanvas.width, reviewCanvas.height);
  drawNodes(reviewCtx, nodes);
  document.getElementById("nodeCount").textContent = `${nodes.length} titik`;
}

document.getElementById("modeAddBtn").addEventListener("click", () => {
  reviewMode = "add";
  document.getElementById("modeAddBtn").classList.add("btn-primary");
  document.getElementById("modeAddBtn").classList.remove("btn-outline");
  document.getElementById("modeDelBtn").classList.remove("btn-primary");
  document.getElementById("modeDelBtn").classList.add("btn-outline");
});

document.getElementById("modeDelBtn").addEventListener("click", () => {
  reviewMode = "del";
  document.getElementById("modeDelBtn").classList.add("btn-primary");
  document.getElementById("modeDelBtn").classList.remove("btn-outline");
  document.getElementById("modeAddBtn").classList.remove("btn-primary");
  document.getElementById("modeAddBtn").classList.add("btn-outline");
});

reviewCanvas.addEventListener("click", async e => {
  const { x, y } = canvasXY(reviewCanvas, e);
  const hit = hitNode(x, y);

  if (reviewMode === "del" && hit) {
    await apiFetch(`/api/nodes/${hit.id}?session_id=${sessionId}`, { method: "DELETE" });
    nodes = nodes.filter(n => n.id !== hit.id);
    renderReview();
    return;
  }

  if (reviewMode === "add") {
    const label = document.getElementById("newNodeType").value;
    const added = await apiFetch("/api/nodes", {
      method: "POST",
      body: JSON.stringify({ session_id: sessionId, x, y, label }),
    });
    nodes.push(added);
    renderReview();
  }
});

document.getElementById("goGraphBtn").addEventListener("click", () => {
  showPanel(4);
  renderGraph();
});

/* =========================================================== */
/*  STEP 4 — BUILD GRAPH                                       */
/* =========================================================== */

const graphCanvas = document.getElementById("graphCanvas");
const graphCtx    = graphCanvas.getContext("2d");

// pending edge modal state
let pendingEdge = null;

function renderGraph() {
  if (imageW && imageH) resizeCanvas(graphCanvas, imageW, imageH);
  drawBackground(graphCtx, graphCanvas.width, graphCanvas.height);
  drawEdges(graphCtx, edges, nodeMap(), null);
  drawNodes(graphCtx, nodes);

  // Highlight first selected node
  if (graphSelectFirst) {
    const n = nodes.find(nd => nd.id === graphSelectFirst);
    if (n) {
      graphCtx.beginPath();
      graphCtx.arc(n.x, n.y, NODE_R + 5, 0, Math.PI * 2);
      graphCtx.strokeStyle = "#fbbf24";
      graphCtx.lineWidth   = 3;
      graphCtx.stroke();
    }
  }

  document.getElementById("edgeCount").textContent = `${edges.length} edge`;
  renderEdgeTable();
}

graphCanvas.addEventListener("click", e => {
  const { x, y } = canvasXY(graphCanvas, e);
  const hit = hitNode(x, y);
  if (!hit) { graphSelectFirst = null; renderGraph(); return; }

  if (!graphSelectFirst) {
    graphSelectFirst = hit.id;
    renderGraph();
    return;
  }

  if (graphSelectFirst === hit.id) {
    graphSelectFirst = null; renderGraph(); return;
  }

  // Open modal for params
  pendingEdge = { source: graphSelectFirst, target: hit.id };
  graphSelectFirst = null;
  document.getElementById("edgeModalDesc").textContent =
    `Hubungkan ${pendingEdge.source} → ${pendingEdge.target}`;
  document.getElementById("edgeModal").classList.remove("hidden");
});

document.getElementById("edgeModalOk").addEventListener("click", async () => {
  if (!pendingEdge) return;
  document.getElementById("edgeModal").classList.add("hidden");
  const lanes  = +document.getElementById("edgeLanes").value  || 2;
  const demand = +document.getElementById("edgeDemand").value || 500;

  try {
    const edge = await apiFetch("/api/edges", {
      method: "POST",
      body: JSON.stringify({
        session_id: sessionId,
        source: pendingEdge.source,
        target: pendingEdge.target,
        lanes, demand,
      }),
    });
    edges.push(edge);
    renderGraph();
    toast(`Edge ${edge.id} ditambahkan`, "success");
  } catch (err) {
    toast(err.message, "error");
  }
  pendingEdge = null;
});

document.getElementById("edgeModalCancel").addEventListener("click", () => {
  document.getElementById("edgeModal").classList.add("hidden");
  pendingEdge = null;
});

/* ---- Auto-suggest ---- */
document.getElementById("suggestEdgesBtn").addEventListener("click", async () => {
  const maxDist = +document.getElementById("suggestDistInput").value || 150;
  try {
    const pairs = await apiFetch("/api/edges/suggest", {
      method: "POST",
      body: JSON.stringify({ session_id: sessionId, max_dist: maxDist }),
    });

    if (!pairs.length) { toast("Tidak ada saran edge baru"); return; }

    for (const { source, target } of pairs) {
      const edge = await apiFetch("/api/edges", {
        method: "POST",
        body: JSON.stringify({
          session_id: sessionId, source, target,
          lanes: 2, demand: 500,
        }),
      });
      edges.push(edge);
    }
    renderGraph();
    toast(`${pairs.length} edge disarankan`, "success");
  } catch (err) {
    toast(err.message, "error");
  }
});

/* ---- Clear edges ---- */
document.getElementById("clearEdgesBtn").addEventListener("click", async () => {
  for (const e of [...edges]) {
    await apiFetch(`/api/edges/${e.id}?session_id=${sessionId}`, { method: "DELETE" });
  }
  edges = [];
  renderGraph();
  toast("Semua edge dihapus");
});

/* ---- Edge table ---- */
function renderEdgeTable() {
  const tbody = document.getElementById("edgeTbody");
  tbody.innerHTML = "";
  edges.forEach(e => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${e.id}</td>
      <td>${e.source}</td>
      <td>${e.target}</td>
      <td>${e.length_m}</td>
      <td><input type="number" value="${e.lanes}" min="1" max="8"
           onchange="updateEdge('${e.id}', 'lanes', +this.value)"/></td>
      <td><input type="number" value="${e.demand}" min="0"
           onchange="updateEdge('${e.id}', 'demand', +this.value)"/></td>
      <td>${e.capacity}</td>
      <td>${e.load_ratio}</td>
      <td><button class="btn btn-sm btn-danger" onclick="deleteEdge('${e.id}')">🗑</button></td>
    `;
    tbody.appendChild(tr);
  });
}

window.updateEdge = async (eid, field, val) => {
  try {
    const updated = await apiFetch(`/api/edges/${eid}`, {
      method: "PUT",
      body: JSON.stringify({ session_id: sessionId, [field]: val }),
    });
    const idx = edges.findIndex(e => e.id === eid);
    if (idx >= 0) edges[idx] = updated;
    renderGraph();
  } catch (err) {
    toast(err.message, "error");
  }
};

window.deleteEdge = async (eid) => {
  await apiFetch(`/api/edges/${eid}?session_id=${sessionId}`, { method: "DELETE" });
  edges = edges.filter(e => e.id !== eid);
  renderGraph();
  toast(`Edge ${eid} dihapus`);
};

document.getElementById("goAnalyzeBtn").addEventListener("click", () => {
  showPanel(5);
});

/* =========================================================== */
/*  STEP 5 — ANALYSIS                                          */
/* =========================================================== */

document.getElementById("runAnalysisBtn").addEventListener("click", async () => {
  const btn    = document.getElementById("runAnalysisBtn");
  const status = document.getElementById("analysisStatus");
  btn.disabled = true;
  status.innerHTML = '<span class="spinner"></span> Menghitung…';

  try {
    const data = await apiFetch("/api/analyze", {
      method: "POST",
      body: JSON.stringify({ session_id: sessionId }),
    });

    // Update edges with risk
    riskEdgeMap = {};
    data.edges.forEach(re => {
      riskEdgeMap[re.id] = re;
      const e = edges.find(ed => ed.id === re.id);
      if (e) {
        e.risk_level = re.risk_level;
        e.risk_label = re.risk_label;
        e.load_ratio = re.load_ratio;
      }
    });

    renderRiskCards(data.clusters);
    reportText = data.report;
    document.getElementById("reportText").textContent  = reportText;
    document.getElementById("reportWrap").classList.remove("hidden");

    status.textContent = "Selesai ✓";
    toast("Analisis selesai", "success");
  } catch (err) {
    status.textContent = "Error: " + err.message;
    toast(err.message, "error");
  } finally {
    btn.disabled = false;
  }
});

function renderRiskCards(clusters) {
  const wrap = document.getElementById("riskCards");
  wrap.innerHTML = "";
  clusters.forEach(c => {
    const card = document.createElement("div");
    card.className = "risk-card";
    card.style.borderColor = c.color;
    card.innerHTML = `
      <div class="rc-label">${c.label}</div>
      <div class="rc-count" style="color:${c.color}">${c.count}</div>
      <div class="rc-avg">edge · avg load: ${c.avg_load} · maks: ${c.max_load}</div>
    `;
    wrap.appendChild(card);
  });
}

/* ---- Overlay ---- */
document.getElementById("genOverlayBtn").addEventListener("click", async () => {
  try {
    const data = await apiFetch("/api/overlay", {
      method: "POST",
      body: JSON.stringify({ session_id: sessionId }),
    });
    const img = new Image();
    img.onload = () => {
      const canvas = document.getElementById("overlayCanvas");
      resizeCanvas(canvas, img.width, img.height);
      const ctx = canvas.getContext("2d");
      ctx.drawImage(img, 0, 0);
    };
    img.src = "data:image/png;base64," + data.image;
    toast("Overlay dihasilkan", "success");
  } catch (err) {
    toast(err.message, "error");
  }
});

/* ---- Download report ---- */
document.getElementById("downloadReportBtn").addEventListener("click", () => {
  const blob = new Blob([reportText], { type: "text/plain" });
  const a    = document.createElement("a");
  a.href     = URL.createObjectURL(blob);
  a.download = "laporan_trafficous.txt";
  a.click();
});

/* =========================================================== */
/*  STEP NAV (click header buttons)                            */
/* =========================================================== */

document.querySelectorAll(".step").forEach(btn => {
  btn.addEventListener("click", () => {
    const s = +btn.dataset.step;
    showPanel(s);
    if (s === 3) renderReview();
    if (s === 4) renderGraph();
  });
});
