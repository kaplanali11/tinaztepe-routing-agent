"""Tınaztepe rota planlayıcı: arayüz (K3) için tek giriş noktası (K2).

    from core.planner import plan_route
    sonuc = plan_route(38.4189, 27.1287, hour=8, mode="car")      # araba
    sonuc = plan_route(38.4189, 27.1287, hour=8, mode="transit")  # ESHOT/İZBAN

Dönen RouteResult: beklenen süre (MDP), klasik Dijkstra (serbest akış) süresi,
rota koordinatları (Folium için) ve toplu taşımada binilen hatlar.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import networkx as nx

try:
    from core.delay_model import DelayMatrix
    from core.graph_adapter import (corridor_subgraph, distance_to_goal, free_flow_minutes,
                                    load_drive_graph, nearest_node)
    from core.mdp_agent import RoutingMDPAgent, TinaztepeMDPState
    from core.transit_graph import attach_point, build_transit_graph, load_patterns
except ImportError:  # pragma: no cover
    from delay_model import DelayMatrix
    from graph_adapter import (corridor_subgraph, distance_to_goal, free_flow_minutes,
                               load_drive_graph, nearest_node)
    from mdp_agent import RoutingMDPAgent, TinaztepeMDPState
    from transit_graph import attach_point, build_transit_graph, load_patterns

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROAD_PATH = os.path.join(ROOT, "data", "izmir_full_drive.graphml")
GTFS_ROOT = os.path.join(ROOT, "data", "gtfs_izmir")
TINAZTEPE: Tuple[float, float] = (38.3712, 27.1963)  # (enlem, boylam)

_cache: Dict[str, object] = {}


@dataclass
class RouteResult:
    """Planlayıcı çıktısı."""
    mode: str
    hour: float
    day_type: str
    expected_min: float            # MDP beklenen varış süresi (dk)
    free_flow_min: float           # Klasik Dijkstra / belirsizliksiz süre (dk)
    coords: List[Tuple[float, float]] = field(default_factory=list)  # (enlem, boylam)
    lines: List[str] = field(default_factory=list)                   # binilen hatlar

    @property
    def delay_min(self) -> float:
        """Belirsizliğin eklediği beklenen gecikme (dk)."""
        return self.expected_min - self.free_flow_min


def _delay_fns(day_type: str, weather: str = "clear"):
    matrix = DelayMatrix(
        day_type="weekday" if day_type == "weekday" else "weekend",
        weather=weather,
    )
    return matrix.agent_functions()


def plan_car(lat: float, lon: float, hour: float, day_type: str = "weekday",
             weather: str = "clear") -> RouteResult:
    """Araba ile Tınaztepe'ye beklenen süre ve rota."""
    if "road" not in _cache:
        _cache["road"] = load_drive_graph(ROAD_PATH)
    g = _cache["road"]
    goal = nearest_node(g, *TINAZTEPE)
    origin = nearest_node(g, lat, lon)
    base = free_flow_minutes(g, origin, goal)
    sub = corridor_subgraph(g, origin, goal, slack=1.18 if base < 14 else 1.12, extra_min=1.5)
    t_fn, d_fn = _delay_fns(day_type, weather)
    agent = RoutingMDPAgent(sub, goal, traffic_fn=t_fn, delay_fn=d_fn)
    start = TinaztepeMDPState(origin, hour * 60, "car")
    agent.value_iteration(start, horizon_min=max(45.0, base * 3.0))
    actions = agent.extract_policy(start, max_steps=3000)
    nodes = [origin] + [a.target for a in actions]
    coords = [(sub.nodes[n]["y"], sub.nodes[n]["x"]) for n in nodes]
    return RouteResult("car", hour, day_type, agent.compute_value(start)[0], base, coords, [])


def plan_transit(lat: float, lon: float, hour: float, day_type: str = "weekday",
                 weather: str = "clear") -> RouteResult:
    """ESHOT/İZBAN ile Tınaztepe'ye beklenen süre ve rota (yürüme + aktarma dahil)."""
    gtfs_day = day_type if day_type in ("weekday", "saturday", "sunday") else "weekday"
    key = f"patterns_{gtfs_day}"
    if key not in _cache:
        _cache[key] = load_patterns(GTFS_ROOT, gtfs_day)
    g = build_transit_graph(_cache[key], int(hour))
    origin = attach_point(g, lat, lon, goal=False)
    goal = attach_point(g, *TINAZTEPE, goal=True)
    try:
        base = nx.shortest_path_length(g, origin, goal, weight="free_min")
    except nx.NetworkXNoPath:
        raise ValueError("Bu saatte toplu taşıma ile Tınaztepe'ye bağlantı bulunamadı.")
    sub = corridor_subgraph(g, origin, goal, slack=1.1, extra_min=2.0)
    t_fn, d_fn = _delay_fns(day_type, weather)
    agent = RoutingMDPAgent(sub, goal, traffic_fn=t_fn, delay_fn=d_fn)
    start = TinaztepeMDPState(origin, hour * 60, "transit")
    agent.value_iteration(start, horizon_min=max(60.0, base * 2.0 + 30.0))
    actions = agent.extract_policy(start, max_steps=3000)
    nodes = [origin] + [a.target for a in actions]
    coords = [(sub.nodes[n]["lat"], sub.nodes[n]["lon"]) for n in nodes]
    lines: List[str] = []
    for prev, cur in zip(nodes, nodes[1:]):
        if prev[0] == "S" and cur[0] == "B":
            lines.append(str(sub.nodes[cur]["line"]))
    return RouteResult("transit", hour, day_type, agent.compute_value(start)[0], base,
                       coords, lines)


def plan_route(lat: float, lon: float, hour: float, day_type: str = "weekday",
               mode: str = "car", weather: str = "clear") -> RouteResult:
    """Arayüzün çağıracağı genel fonksiyon (mode: 'car' veya 'transit')."""
    if mode == "car":
        return plan_car(lat, lon, hour, day_type, weather)
    if mode == "transit":
        return plan_transit(lat, lon, hour, day_type, weather)
    raise ValueError("mode 'car' veya 'transit' olmalıdır.")


if __name__ == "__main__":
    import time
    places = [("Bornova", 38.4660, 27.2150), ("Konak", 38.4189, 27.1287),
              ("Karşıyaka", 38.4592, 27.1100), ("Gaziemir", 38.3190, 27.1330)]
    for name, la, lo in places:
        for mode in ("car", "transit"):
            t = time.time()
            try:
                r = plan_route(la, lo, 8, "weekday", mode)
                extra = f" | hatlar: {', '.join(r.lines)}" if r.lines else ""
                print(f"{name:10s} {mode:7s} 08:00 beklenen {r.expected_min:5.1f} dk "
                      f"(belirsizliksiz {r.free_flow_min:5.1f}) {time.time()-t:4.0f} sn{extra}",
                      flush=True)
            except ValueError as e:
                print(f"{name:10s} {mode:7s} hata: {e}", flush=True)

