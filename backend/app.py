"""
app.py  —  Flask back-end for Trafficous
"""

import os
import uuid
import json
import base64
from io import BytesIO

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from PIL import Image, ImageDraw, ImageFont

from graph_utils import TrafficGraph, run_kmeans_risk, generate_report, RISK_COLORS

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
FRONTEND    = os.path.join(BASE_DIR, "..", "frontend")
UPLOAD_DIR  = os.path.join(BASE_DIR, "..", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(
    __name__,
    static_folder=os.path.join(FRONTEND, "static"),
    template_folder=os.path.join(FRONTEND, "templates"),
)
CORS(app)

# In-memory session store  { session_id: { graph, image_path, scale } }
SESSIONS: dict[str, dict] = {}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _get_session(session_id: str) -> dict:
    if session_id not in SESSIONS:
        SESSIONS[session_id] = {
            "graph":      TrafficGraph(),
            "image_path": None,
            "scale":      1.0,       # metres per pixel
        }
    return SESSIONS[session_id]


def _pil_to_b64(img: Image.Image, fmt="PNG") -> str:
    buf = BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()


def _draw_overlay(pil_img: Image.Image, nodes: list, edges: list,
                  risk_map: dict) -> Image.Image:
    """Draw nodes and coloured edges on a copy of pil_img."""
    overlay = pil_img.copy().convert("RGBA")
    draw    = ImageDraw.Draw(overlay)

    # Draw edges
    for edge in edges:
        eid   = edge["id"]
        color = risk_map.get(eid, "#888888")
        src   = edge["source"]
        tgt   = edge["target"]
        # Find node positions
        n_map = {n["id"]: n for n in nodes}
        if src in n_map and tgt in n_map:
            x1, y1 = n_map[src]["x"], n_map[src]["y"]
            x2, y2 = n_map[tgt]["x"], n_map[tgt]["y"]
            draw.line([(x1, y1), (x2, y2)], fill=color, width=4)

    # Draw nodes
    R = 10
    for node in nodes:
        x, y = node["x"], node["y"]
        fill = "#3b82f6" if node["label"] == "4-way" else "#8b5cf6"
        draw.ellipse([(x - R, y - R), (x + R, y + R)], fill=fill, outline="white", width=2)

    return overlay.convert("RGB")


# ---------------------------------------------------------------------------
# Routes — static files
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    from flask import render_template
    return render_template("index.html")


@app.route("/static/<path:filename>")
def static_files(filename):
    return send_from_directory(app.static_folder, filename)


# ---------------------------------------------------------------------------
# API: upload image
# ---------------------------------------------------------------------------
@app.route("/api/upload", methods=["POST"])
def upload_image():
    if "image" not in request.files:
        return jsonify({"error": "No image file"}), 400

    file       = request.files["image"]
    session_id = request.form.get("session_id") or str(uuid.uuid4())
    scale      = float(request.form.get("scale", 1.0))

    filename  = f"{session_id}.png"
    save_path = os.path.join(UPLOAD_DIR, filename)
    img = Image.open(file.stream).convert("RGB")
    img.save(save_path)

    sess = _get_session(session_id)
    sess["image_path"] = save_path
    sess["scale"]      = scale
    sess["graph"]      = TrafficGraph()   # reset graph on new upload

    return jsonify({
        "session_id": session_id,
        "width":      img.width,
        "height":     img.height,
        "scale":      scale,
    })


# ---------------------------------------------------------------------------
# API: scan image with CNN
# ---------------------------------------------------------------------------
@app.route("/api/scan", methods=["POST"])
def scan():
    data       = request.get_json()
    session_id = data.get("session_id")
    if not session_id or session_id not in SESSIONS:
        return jsonify({"error": "Invalid session"}), 400

    sess = SESSIONS[session_id]
    if not sess["image_path"]:
        return jsonify({"error": "No image uploaded"}), 400

    try:
        from model_utils import scan_image
        img  = Image.open(sess["image_path"])
        hits = scan_image(img, sess["scale"])
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    # Register detected nodes in the graph
    graph = sess["graph"]
    graph.nodes.clear()
    graph.edges.clear()
    for i, h in enumerate(hits):
        nid = f"n{i + 1}"
        graph.add_node(nid, h["x"], h["y"], h["label"], h["confidence"])

    return jsonify({
        "nodes":    [n.to_dict() for n in graph.nodes.values()],
        "count":    len(hits),
    })


# ---------------------------------------------------------------------------
# API: manual / reviewed node list
# ---------------------------------------------------------------------------
@app.route("/api/nodes", methods=["GET"])
def get_nodes():
    session_id = request.args.get("session_id")
    sess = _get_session(session_id)
    return jsonify([n.to_dict() for n in sess["graph"].nodes.values()])


@app.route("/api/nodes", methods=["POST"])
def add_node():
    data       = request.get_json()
    session_id = data.get("session_id")
    sess       = _get_session(session_id)
    graph      = sess["graph"]

    nid = data.get("id") or f"n{len(graph.nodes) + 1}"
    graph.add_node(
        nid,
        float(data["x"]),
        float(data["y"]),
        data.get("label", "4-way"),
        float(data.get("confidence", 1.0)),
    )
    return jsonify(graph.nodes[nid].to_dict())


@app.route("/api/nodes/<node_id>", methods=["PUT"])
def update_node(node_id):
    data       = request.get_json()
    session_id = data.get("session_id")
    sess       = _get_session(session_id)
    graph      = sess["graph"]

    allowed = {"x", "y", "label", "confidence"}
    kwargs  = {k: v for k, v in data.items() if k in allowed}
    try:
        graph.update_node(node_id, **kwargs)
    except KeyError as e:
        return jsonify({"error": str(e)}), 404
    return jsonify(graph.nodes[node_id].to_dict())


@app.route("/api/nodes/<node_id>", methods=["DELETE"])
def delete_node(node_id):
    session_id = request.args.get("session_id")
    sess       = _get_session(session_id)
    sess["graph"].remove_node(node_id)
    return jsonify({"deleted": node_id})


# ---------------------------------------------------------------------------
# API: edges
# ---------------------------------------------------------------------------
@app.route("/api/edges", methods=["GET"])
def get_edges():
    session_id = request.args.get("session_id")
    sess       = _get_session(session_id)
    return jsonify([e.to_dict() for e in sess["graph"].edges.values()])


@app.route("/api/edges", methods=["POST"])
def add_edge():
    data       = request.get_json()
    session_id = data.get("session_id")
    sess       = _get_session(session_id)

    try:
        eid = sess["graph"].add_edge(
            data["source"],
            data["target"],
            scale_m_per_px=sess["scale"],
            lanes=int(data.get("lanes", 2)),
            demand=float(data.get("demand", 500)),
        )
    except KeyError as e:
        return jsonify({"error": str(e)}), 400

    return jsonify(sess["graph"].edges[eid].to_dict())


@app.route("/api/edges/<edge_id>", methods=["PUT"])
def update_edge(edge_id):
    data       = request.get_json()
    session_id = data.get("session_id")
    sess       = _get_session(session_id)
    allowed    = {"lanes", "demand"}
    kwargs     = {k: v for k, v in data.items() if k in allowed}
    try:
        sess["graph"].update_edge(edge_id, scale_m_per_px=sess["scale"], **kwargs)
    except KeyError as e:
        return jsonify({"error": str(e)}), 404
    return jsonify(sess["graph"].edges[edge_id].to_dict())


@app.route("/api/edges/<edge_id>", methods=["DELETE"])
def delete_edge(edge_id):
    session_id = request.args.get("session_id")
    sess       = _get_session(session_id)
    sess["graph"].remove_edge(edge_id)
    return jsonify({"deleted": edge_id})


@app.route("/api/edges/suggest", methods=["POST"])
def suggest_edges():
    data       = request.get_json()
    session_id = data.get("session_id")
    max_dist   = float(data.get("max_dist", 150))
    sess       = _get_session(session_id)
    pairs      = sess["graph"].suggest_edges(max_dist)
    return jsonify([{"source": a, "target": b} for a, b in pairs])


# ---------------------------------------------------------------------------
# API: risk analysis
# ---------------------------------------------------------------------------
@app.route("/api/analyze", methods=["POST"])
def analyze():
    data       = request.get_json()
    session_id = data.get("session_id")
    sess       = _get_session(session_id)
    graph      = sess["graph"]

    if not graph.edges:
        return jsonify({"error": "No edges to analyze"}), 400

    result  = run_kmeans_risk(graph)
    report  = generate_report(graph, result)

    return jsonify({
        "clusters": result["clusters"],
        "edges":    result["edges"],
        "report":   report,
    })


# ---------------------------------------------------------------------------
# API: overlay image
# ---------------------------------------------------------------------------
@app.route("/api/overlay", methods=["POST"])
def overlay():
    data       = request.get_json()
    session_id = data.get("session_id")
    sess       = _get_session(session_id)

    if not sess["image_path"]:
        return jsonify({"error": "No image"}), 400

    graph   = sess["graph"]
    nodes   = [n.to_dict() for n in graph.nodes.values()]
    edges   = [e.to_dict() for e in graph.edges.values()]
    risk_map = {e["id"]: RISK_COLORS.get(e["risk_level"], "#888") for e in edges}

    pil_img  = Image.open(sess["image_path"])
    result   = _draw_overlay(pil_img, nodes, edges, risk_map)
    b64      = _pil_to_b64(result)

    return jsonify({"image": b64})


# ---------------------------------------------------------------------------
# API: full graph state (for page reload)
# ---------------------------------------------------------------------------
@app.route("/api/state", methods=["GET"])
def get_state():
    session_id = request.args.get("session_id")
    if not session_id or session_id not in SESSIONS:
        return jsonify({"nodes": [], "edges": [], "scale": 1.0})
    sess = SESSIONS[session_id]
    return jsonify({
        **sess["graph"].to_dict(),
        "scale": sess["scale"],
    })


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True, port=5000)
