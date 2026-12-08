"""Gerçek OSMnx graf verisini (K1) MDP ajanının kenar sözleşmesine çeviren adaptör (K2).

K1'in `data/izmir_drive_graph.graphml` dosyasındaki öznitelikler metin (string) ve
metre cinsindendir. Ajan ise sayısal `length_km`, `speed_kph`, `mode`,
`signal_wait_min` bekler. Bu modül:
    * grafı osmnx gerektirmeden networkx ile okur ve dönüştürür,
    * koordinatı en yakın düğüme eşler,
    * büyük graf üzerinde Value Iteration'ı mümkün kılan koridor alt grafı çıkarır.
"""
from __future__ import annotations

import math
import re
import unicodedata
from typing import Dict, Hashable, Tuple

import networkx as nx

try:
    from core.campus import in_closed_gate_zone
except ImportError:  # pragma: no cover
    from campus import in_closed_gate_zone

DEFAULT_SPEED_KPH = 30.0
SIGNAL_WAIT_MIN = 0.5  # trafik ışığı olan düğümde ortalama bekleme (dk)

def _is_closed_edge(mid_lat: float, mid_lon: float) -> bool:
    """Kenar, Buca Metrosu inşaatı nedeniyle kapalı kapının (core/campus.py) bölgesinde mi?"""
    return in_closed_gate_zone(mid_lat, mid_lon)


_TR_MAP = str.maketrans("çğıöşüâîû", "cgiosuaiu")
_STRIP_WORDS = ("caddesi", "cad.", "bulvari", "blv.", "sokagi", "sokak", "sk.", "yanyolu", "yanyol")
_ROAD_ALIASES = {"caherdudayev": "cahardudayev", "havalimanisosesi": "akcay"}


def normalize_road_key(name: str) -> str:
    """OSM yol adını İZUM cadde profiliyle O(1) eşleştirmek için normalize eder."""
    if not name:
        return ""
    s = unicodedata.normalize("NFKC", str(name).lower()).translate(_TR_MAP)
    for w in _STRIP_WORDS:
        s = s.replace(w, "")
    key = re.sub(r"[^a-z0-9]", "", s)
    return _ROAD_ALIASES.get(key, key)


def _to_float(value, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def load_drive_graph(path: str, skip_closed: bool = True) -> nx.MultiDiGraph:
    """GraphML dosyasını okuyup ajan sözleşmesine uygun sayısal graf döndürür.

    Her kenara: mode='drive', length_km, speed_kph, signal_wait_min ve
    free_min (serbest akış süresi, dk) eklenir. Düğümlere float x (boylam), y (enlem).
    skip_closed=True iken metro çalışması nedeniyle kapalı olan Batı Kapısı kenarları atlanır.
    """
    raw = nx.read_graphml(path)
    g = nx.MultiDiGraph()
    for n, d in raw.nodes(data=True):
        g.add_node(n, x=float(d["x"]), y=float(d["y"]), highway=d.get("highway", ""))
    for u, v, k, d in raw.edges(keys=True, data=True):
        length_km = _to_float(d.get("length"), 0.0) / 1000.0
        speed = _to_float(d.get("speed_kph"), DEFAULT_SPEED_KPH)
        if speed <= 0:
            speed = DEFAULT_SPEED_KPH
        hw = str(d.get("highway", ""))
        v_node = raw.nodes[v]
        mid_lat = 0.5 * (float(raw.nodes[u]["y"]) + float(v_node["y"]))
        mid_lon = 0.5 * (float(raw.nodes[u]["x"]) + float(v_node["x"]))
        if skip_closed and _is_closed_edge(mid_lat, mid_lon):
            continue
        if v_node.get("highway") == "traffic_signals":
            wait = SIGNAL_WAIT_MIN
        elif hw in ("primary", "primary_link", "secondary", "secondary_link", "trunk", "trunk_link", "tertiary") and _to_float(v_node.get("street_count"), 0) >= 3:
            wait = 0.12  # şehir içi ana arter kavşak yavaşlaması
        else:
            wait = 0.0
        raw_name = str(d.get("name", ""))
        g.add_edge(
            u, v, k, mode="drive", length_km=length_km, speed_kph=speed,
            signal_wait_min=wait, highway=hw, name=raw_name,
            road_key=normalize_road_key(raw_name),
            mid_lat=mid_lat, mid_lon=mid_lon,
            geometry=d.get("geometry", ""),
            free_min=length_km / speed * 60.0 + wait,
        )
    return g


def nearest_node(g: nx.Graph, lat: float, lon: float) -> Hashable:
    """Koordinata en yakın graf düğümünü döndürür (eş dikdörtgensel yaklaşım)."""
    cos_lat = math.cos(math.radians(lat))
    best, best_d = None, float("inf")
    for n, d in g.nodes(data=True):
        dist = (d["y"] - lat) ** 2 + ((d["x"] - lon) * cos_lat) ** 2
        if dist < best_d:
            best, best_d = n, dist
    return best


def free_flow_minutes(g: nx.Graph, source: Hashable, target: Hashable) -> float:
    """Trafiksiz (serbest akış) en kısa süre; klasik Dijkstra taban çizgisi."""
    return nx.shortest_path_length(g, source, target, weight="free_min")


def corridor_subgraph(g: nx.MultiDiGraph, origin: Hashable, goal: Hashable,
                      slack: float = 1.15, extra_min: float = 1.0) -> nx.MultiDiGraph:
    """Origin-goal arasındaki 'makul' düğümlerden oluşan alt graf.

    Düğüm tutulur eğer: süre(origin->n) + süre(n->goal) <= slack*süre(origin->goal)+extra.
    Bu, 8-bin düğümlü grafta Value Iteration'ı pratik hale getiren standart
    bir durum uzayı küçültme adımıdır (rota alternatifleri korunur).
    """
    d_from = nx.single_source_dijkstra_path_length(g, origin, weight="free_min")
    d_to = nx.single_source_dijkstra_path_length(g.reverse(copy=False), goal, weight="free_min")
    limit = slack * d_from[goal] + extra_min
    keep = [n for n in d_from if n in d_to and d_from[n] + d_to[n] <= limit]
    return g.subgraph(keep).copy()


def distance_to_goal(g: nx.MultiDiGraph, goal: Hashable) -> Dict[Hashable, float]:
    """Her düğümden hedefe serbest akış süresi (dk); Value Iteration sıralaması için."""
    return nx.single_source_dijkstra_path_length(g.reverse(copy=False), goal, weight="free_min")


def load_stops(path: str) -> Dict[str, Tuple[str, float, float]]:
    """stops.txt -> {stop_id: (ad, enlem, boylam)} (UTF-8)."""
    import csv
    with open(path, encoding="utf-8") as f:
        return {r["stop_id"]: (r["stop_name"], float(r["stop_lat"]), float(r["stop_lon"]))
                for r in csv.DictReader(f)}


if __name__ == "__main__":
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from core.mdp_agent import RoutingMDPAgent, TinaztepeMDPState

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    G = load_drive_graph(os.path.join(root, "data", "izmir_drive_graph.graphml"))
    stops = load_stops(os.path.join(root, "data", "gtfs_buca", "stops.txt"))
    print(f"Graf: {G.number_of_nodes()} düğüm, {G.number_of_edges()} kenar")

    goal_name, glat, glon = stops["10001"]
    goal = nearest_node(G, glat, glon)
    print(f"Hedef: {goal_name} -> düğüm {goal}")

    for sid in ("10002", "10003", "10004", "10005"):
        name, lat, lon = stops[sid]
        origin = nearest_node(G, lat, lon)
        try:
            base = free_flow_minutes(G, origin, goal)
        except nx.NetworkXNoPath:
            print(f"{name}: hedefe yol yok (graf bağlı değil), atlandı")
            continue
        sub = corridor_subgraph(G, origin, goal)
        agent = RoutingMDPAgent(sub, goal)
        agent.node_order = distance_to_goal(sub, goal)
        row = []
        for hour in (3, 8, 13, 18):
            s = TinaztepeMDPState(origin, hour * 60, "car")
            agent.values.clear()
            agent.value_iteration(s, max_iters=40, epsilon=1e-3, horizon_min=30)
            row.append(f"{hour:02d}:00={agent.compute_value(s)[0]:5.1f}")
        print(f"{name}: serbest akış {base:4.1f} dk | beklenen süre (dk) "
              + "  ".join(row) + f" | alt graf {sub.number_of_nodes()} düğüm")

