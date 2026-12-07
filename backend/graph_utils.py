"""
graph_utils.py
Builds the intersection graph and computes per-edge load ratios.
Also runs K-Means clustering to assign risk levels to edges.
"""

from __future__ import annotations
import math
from dataclasses import dataclass, field, asdict
from typing import Optional


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Node:
    id: str
    x: float          # image pixels
    y: float
    label: str        # "3-way" | "4-way"
    confidence: float = 1.0

    def to_dict(self):
        return asdict(self)


@dataclass
class Edge:
    id: str
    source: str       # node id
    target: str       # node id
    length_m: float   # metres (derived from pixel distance + scale)
    lanes: int   = 2
    demand: float = 1.0   # vehicles / hour (user-supplied)

    # Computed
    capacity: float  = 0.0   # vehicles / hour
    load_ratio: float = 0.0  # demand / capacity
    risk_level: int   = 0    # 0=low 1=medium 2=high (K-Means label)
    risk_label: str   = "low"

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------------------
# Capacity model (HCM-simplified)
# ---------------------------------------------------------------------------
CAPACITY_PER_LANE = 1800   # veh/h per lane (standard HCM free-flow)

def compute_capacity(lanes: int) -> float:
    return lanes * CAPACITY_PER_LANE


def compute_load_ratio(demand: float, capacity: float) -> float:
    if capacity <= 0:
        return 999.0
    return round(demand / capacity, 4)


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

class TrafficGraph:
    def __init__(self):
        self.nodes: dict[str, Node] = {}
        self.edges: dict[str, Edge] = {}
        self._edge_counter = 0

    # --- nodes ---

    def add_node(self, node_id: str, x: float, y: float,
                 label: str = "4-way", confidence: float = 1.0):
        self.nodes[node_id] = Node(node_id, x, y, label, confidence)

    def update_node(self, node_id: str, **kwargs):
        if node_id not in self.nodes:
            raise KeyError(f"Node {node_id!r} not found")
        n = self.nodes[node_id]
        for k, v in kwargs.items():
            setattr(n, k, v)

    def remove_node(self, node_id: str):
        self.nodes.pop(node_id, None)
        # Remove all edges touching this node
        to_del = [eid for eid, e in self.edges.items()
                  if e.source == node_id or e.target == node_id]
        for eid in to_del:
            self.edges.pop(eid)

    # --- edges ---

    def add_edge(self, source: str, target: str,
                 scale_m_per_px: float = 1.0,
                 lanes: int = 2,
                 demand: float = 500.0) -> str:
        if source not in self.nodes or target not in self.nodes:
            raise KeyError("Both nodes must exist before adding an edge")

        # Avoid duplicate edges
        for e in self.edges.values():
            if {e.source, e.target} == {source, target}:
                return e.id

        self._edge_counter += 1
        eid = f"e{self._edge_counter}"

        n1, n2   = self.nodes[source], self.nodes[target]
        px_dist  = math.hypot(n1.x - n2.x, n1.y - n2.y)
        length_m = round(px_dist * scale_m_per_px, 1)

        cap  = compute_capacity(lanes)
        lr   = compute_load_ratio(demand, cap)

        edge = Edge(
            id=eid, source=source, target=target,
            length_m=length_m, lanes=lanes, demand=demand,
            capacity=cap, load_ratio=lr,
        )
        self.edges[eid] = edge
        return eid

    def update_edge(self, edge_id: str, scale_m_per_px: float = 1.0, **kwargs):
        if edge_id not in self.edges:
            raise KeyError(f"Edge {edge_id!r} not found")
        e = self.edges[edge_id]
        for k, v in kwargs.items():
            setattr(e, k, v)
        # Recompute derived fields
        n1, n2  = self.nodes[e.source], self.nodes[e.target]
        px_dist = math.hypot(n1.x - n2.x, n1.y - n2.y)
        e.length_m = round(px_dist * scale_m_per_px, 1)
        e.capacity  = compute_capacity(e.lanes)
        e.load_ratio = compute_load_ratio(e.demand, e.capacity)

    def remove_edge(self, edge_id: str):
        self.edges.pop(edge_id, None)

    # --- auto-suggest nearby edges ---

    def suggest_edges(self, max_px_dist: float = 150.0) -> list[tuple[str, str]]:
        """Return pairs of node ids that are within max_px_dist pixels of each other."""
        node_list = list(self.nodes.values())
        pairs = []
        for i, a in enumerate(node_list):
            for b in node_list[i + 1:]:
                dist = math.hypot(a.x - b.x, a.y - b.y)
                if dist <= max_px_dist:
                    # Only suggest if no edge already exists
                    already = any(
                        {e.source, e.target} == {a.id, b.id}
                        for e in self.edges.values()
                    )
                    if not already:
                        pairs.append((a.id, b.id))
        return pairs

    # --- serialisation ---

    def to_dict(self):
        return {
            "nodes": [n.to_dict() for n in self.nodes.values()],
            "edges": [e.to_dict() for e in self.edges.values()],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TrafficGraph":
        g = cls()
        for nd in data.get("nodes", []):
            g.nodes[nd["id"]] = Node(**nd)
            # keep counter consistent
        for ed in data.get("edges", []):
            g.edges[ed["id"]] = Edge(**ed)
            num = int(ed["id"][1:]) if ed["id"][1:].isdigit() else 0
            g._edge_counter = max(g._edge_counter, num)
        return g


# ---------------------------------------------------------------------------
# Risk analysis — K-Means on load_ratio
# ---------------------------------------------------------------------------
RISK_LABELS = {0: "low", 1: "medium", 2: "high"}
RISK_COLORS = {0: "#22c55e", 1: "#f59e0b", 2: "#ef4444"}

def run_kmeans_risk(graph: TrafficGraph, n_clusters: int = 3) -> dict:
    """
    Cluster edges by load_ratio into n_clusters groups.
    Returns a dict with cluster stats and updates each edge's risk_level.
    """
    edges = list(graph.edges.values())
    if not edges:
        return {"clusters": [], "edges": []}

    import numpy as np
    from sklearn.cluster import KMeans

    X = np.array([[e.load_ratio] for e in edges])

    # With fewer edges than clusters, reduce k
    k = min(n_clusters, len(edges))
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(X)

    # Sort cluster centres so label 0 = lowest load (lowest risk)
    centres     = km.cluster_centers_.flatten()
    order       = np.argsort(centres)           # sorted low→high
    remap       = {old: new for new, old in enumerate(order)}
    new_labels  = np.array([remap[l] for l in labels])

    result_edges = []
    for edge, lbl in zip(edges, new_labels):
        risk_int        = int(lbl)
        edge.risk_level = risk_int
        edge.risk_label = RISK_LABELS.get(risk_int, "unknown")
        result_edges.append({
            "id":         edge.id,
            "load_ratio": edge.load_ratio,
            "risk_level": edge.risk_level,
            "risk_label": edge.risk_label,
            "color":      RISK_COLORS.get(risk_int, "#888"),
        })

    cluster_stats = []
    for i in range(k):
        group = [e for e, l in zip(edges, new_labels) if l == i]
        if group:
            cluster_stats.append({
                "level":      i,
                "label":      RISK_LABELS.get(i, "unknown"),
                "color":      RISK_COLORS.get(i, "#888"),
                "count":      len(group),
                "avg_load":   round(float(np.mean([e.load_ratio for e in group])), 3),
                "max_load":   round(float(np.max([e.load_ratio for e in group])), 3),
            })

    return {"clusters": cluster_stats, "edges": result_edges}


# ---------------------------------------------------------------------------
# Report generator
# ---------------------------------------------------------------------------
def generate_report(graph: TrafficGraph, risk_result: dict) -> str:
    nodes = list(graph.nodes.values())
    edges = list(graph.edges.values())

    n3 = sum(1 for n in nodes if n.label == "3-way")
    n4 = sum(1 for n in nodes if n.label == "4-way")

    high_risk  = [e for e in edges if e.risk_level == 2]
      
    lines = [
        "# Laporan Analisis Risiko Lalu Lintas",
        "",
        "## Ringkasan Jaringan",
        f"- Total persimpangan terdeteksi : **{len(nodes)}**",
        f"  - Persimpangan 3-arah : {n3}",
        f"  - Persimpangan 4-arah : {n4}",
        f"- Total segmen jalan (edge)     : **{len(edges)}**",
        "",
        "## Distribusi Risiko",
    ]

    for c in risk_result.get("clusters", []):
        lines.append(
            f"- **{c['label'].upper()}** ({c['count']} edge) — "
            f"rata-rata load ratio: {c['avg_load']:.3f}, "
            f"maks: {c['max_load']:.3f}"
        )

    lines += [
        "",
        "## Segmen Berisiko Tinggi",
    ]
    if high_risk:
        for e in high_risk:
            lines.append(
                f"- Edge **{e.id}** "
                f"(node {e.source} → {e.target}): "
                f"load ratio = {e.load_ratio:.3f}, "
                f"demand = {e.demand} veh/h, "
                f"kapasitas = {e.capacity} veh/h, "
                f"panjang = {e.length_m} m"
            )
    else:
        lines.append("- Tidak ada segmen berisiko tinggi.")

    lines += [
        "",
        "## Rekomendasi",
        "- Segmen dengan load ratio > 0.8 perlu penanganan prioritas.",
        "- Pertimbangkan penambahan lajur atau pengaturan sinyal lalu lintas "
          "di persimpangan 4-arah dengan beban tinggi.",
        "- Lakukan survei lapangan untuk memvalidasi data demand.",
    ]

    return "\n".join(lines)
