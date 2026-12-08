"""Tınaztepe rota planlayıcı: harita arayüzü (K3) için tek giriş noktası (K2).

DEÜ Tınaztepe Kampüsü aktif giriş kapıları (Batı Kapısı Buca Metro inşaatı nedeniyle kapalıdır):
    * "dogu" : Buca Doğu / Hukuk Fakültesi - Kuruçeşme Caddesi girişi (38.3676, 27.2017)
    * "ust"  : Üst Giriş / Mühendislik - Tınaztepe Son Durak (90'lı hatlar: 290/390/690) (38.3690, 27.2110)
    * "auto" : Her iki aktif kapıyı değerlendirip en hızlı/güvenilir kapıyı otomatik seçer (varsayılan).

Kullanım:
    from core.planner import plan_route
    sonuc = plan_route(lat, lon, hour=8, day_type="weekday", mode="transit", weather="clear", gate="auto")
"""
from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Tuple

import networkx as nx

try:
    from core.delay_model import DelayMatrix
    from core.graph_adapter import (corridor_subgraph, free_flow_minutes,
                                    load_drive_graph, nearest_node)
    from core.mdp_agent import RoutingMDPAgent, TinaztepeAction, TinaztepeMDPState
    from core.transit_graph import attach_point, build_transit_graph, load_patterns
except ImportError:  # pragma: no cover
    from delay_model import DelayMatrix
    from graph_adapter import (corridor_subgraph, free_flow_minutes,
                               load_drive_graph, nearest_node)
    from mdp_agent import RoutingMDPAgent, TinaztepeAction, TinaztepeMDPState
    from transit_graph import attach_point, build_transit_graph, load_patterns

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROAD_PATH = os.path.join(ROOT, "data", "izmir_full_drive.graphml")
GTFS_ROOT = os.path.join(ROOT, "data", "gtfs_izmir")

# Aktif kampüs girişleri (Batı Kapısı metro çalışması sebebiyle devre dışı bırakılmıştır)
TINAZTEPE_GATES: Dict[str, Tuple[str, float, float]] = {
    "dogu": ("Doğu Kapısı (Hukuk / Kuruçeşme)", 38.3676, 27.2017),
    "ust": ("Üst Giriş (Mühendislik / 90'lı Hatlar)", 38.3690, 27.2110),
}
TINAZTEPE: Tuple[float, float] = (38.3690, 27.2110)  # Varsayılan referans: Üst/Mühendislik

_cache: Dict[str, object] = {}
_LINESTRING_RE = re.compile(r"(-?\d+\.\d+)\s+(-?\d+\.\d+)")


@dataclass
class RouteResult:
    """Planlayıcı çıktısı (Streamlit + Folium arayüzü ve değerlendirme için)."""
    mode: str
    hour: float
    day_type: str
    weather: str
    entry_gate: str                # Seçilen aktif kampüs girişi
    expected_min: float            # MDP beklenen varış süresi (dk)
    free_flow_min: float           # Klasik Dijkstra'nın trafiksiz varsaydığı süre (dk)
    baseline_expected_min: float   # Klasik Dijkstra rotasının o saatteki gerçek beklenen süresi (dk)
    distance_km: float = 0.0
    coords: List[Tuple[float, float]] = field(default_factory=list)           # MDP rotası (lat, lon)
    baseline_coords: List[Tuple[float, float]] = field(default_factory=list)  # Dijkstra rotası (lat, lon)
    lines: List[str] = field(default_factory=list)                            # binilen hatlar
    steps: List[str] = field(default_factory=list)                            # adım adım özet

    @property
    def delay_min(self) -> float:
        """Belirsizliğin eklediği beklenen gecikme (dk)."""
        return self.expected_min - self.free_flow_min

    @property
    def improvement_pct(self) -> float:
        """Klasik Dijkstra rotasına kıyasla beklenen sürede iyileşme oranı (%)."""
        if self.baseline_expected_min <= 0:
            return 0.0
        return max(0.0, (self.baseline_expected_min - self.expected_min) / self.baseline_expected_min * 100.0)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["delay_min"] = round(self.delay_min, 2)
        d["improvement_pct"] = round(self.improvement_pct, 2)
        return d


def _delay_fns(day_type: str, weather: str = "clear"):
    matrix = DelayMatrix(
        day_type="weekday" if day_type == "weekday" else "weekend",
        weather=weather,
    )
    return matrix.agent_functions()


def _edge_coords_car(g: nx.MultiDiGraph, u, v, k: int) -> List[Tuple[float, float]]:
    """Kenar üzerindeki gerçek yol kıvrımlarını (lat, lon) döndürür."""
    geom = g[u][v][k].get("geometry", "")
    if geom and "LINESTRING" in geom:
        pts = [(float(lat), float(lon)) for lon, lat in _LINESTRING_RE.findall(geom)]
        if pts:
            return pts
    return [(g.nodes[u]["y"], g.nodes[u]["x"]), (g.nodes[v]["y"], g.nodes[v]["x"])]


def _evaluate_dijkstra_path(agent: RoutingMDPAgent, g: nx.MultiDiGraph,
                            path_nodes: list, start_min: float, mode: str) -> float:
    """Klasik Dijkstra'nın seçtiği statik rotanın, o saatteki olasılıksal beklenen süresini hesaplar."""
    t = start_min
    total = 0.0
    for u, v in zip(path_nodes, path_nodes[1:]):
        best_k, best_d = min(g[u][v].items(), key=lambda kv: kv[1].get("free_min", 1e9))
        s = TinaztepeMDPState(u, t, mode)
        a_type = agent._action_type_for(best_d)
        outs = agent.get_transition_states_and_probs(s, TinaztepeAction(a_type, v, best_k))
        exp_c = sum(p * c for _, p, c in outs)
        total += exp_c
        t += exp_c
    return total


def _summarize_transit_steps(g: nx.MultiDiGraph, nodes: list, actions: list,
                             gate_label: str) -> Tuple[List[str], List[str]]:
    """Toplu taşıma rotası için okunabilir adım adım yol tarifi ve hat listesi üretir."""
    steps: List[str] = []
    lines: List[str] = []
    i = 0
    while i < len(actions):
        u, a = nodes[i], actions[i]
        v = a.target
        ed = g[u][v][a.edge_key]
        if (u[0] == "P" and v[0] == "S") or (u[0] == "S" and v[0] == "S"):
            walk_total = 0.0
            start_from_origin = (u[0] == "P")
            j = i
            dest_name = g.nodes[v]["name"]
            while j < len(actions) and (
                (nodes[j][0] == "P" and actions[j].target[0] == "S")
                or (nodes[j][0] == "S" and actions[j].target[0] == "S")
            ):
                walk_total += g[nodes[j]][actions[j].target][actions[j].edge_key]["walk_min"]
                dest_name = g.nodes[actions[j].target]["name"]
                j += 1
            if walk_total >= 0.5:
                prefix = "Başlangıçtan" if start_from_origin else "Aktarma için"
                steps.append(f"{prefix} {walk_total:.0f} dk yürü → {dest_name}")
            i = j
        elif u[0] == "S" and v[0] == "B":
            line = str(g.nodes[v]["line"])
            lines.append(line)
            board_stop = g.nodes[u]["name"]
            wait = ed["wait_min"]
            ride = 0.0
            stops_cnt = 0
            j = i + 1
            last_stop = board_stop
            while j < len(actions) and nodes[j][0] == "B" and actions[j].target[0] == "B":
                e2 = g[nodes[j]][actions[j].target][actions[j].edge_key]
                ride += e2["in_vehicle_min"]
                stops_cnt += 1
                last_stop = g.nodes[actions[j].target]["name"]
                j += 1
            steps.append(f"{line} hattına bin ({board_stop}, ort. bekleme ~{wait:.0f} dk, {stops_cnt} durak / {ride:.0f} dk) → {last_stop}")
            i = j
        elif u[0] == "B" and v[0] == "S":
            steps.append(f"Araçtan in / aktarma ({g.nodes[v]['name']})")
            i += 1
        elif v[0] == "P":
            if ed["walk_min"] >= 0.5:
                steps.append(f"{ed['walk_min']:.0f} dk yürü → {gate_label}")
            else:
                steps.append(f"Varış → {gate_label}")
            i += 1
        else:
            i += 1
    return steps, lines


def _plan_car_gate(lat: float, lon: float, hour: float, day_type: str,
                   weather: str, gate_key: str) -> RouteResult:
    gate_label, glat, glon = TINAZTEPE_GATES[gate_key]
    if "road" not in _cache:
        _cache["road"] = load_drive_graph(ROAD_PATH, skip_closed=True)
    g = _cache["road"]
    goal = nearest_node(g, glat, glon)
    origin = nearest_node(g, lat, lon)
    base = free_flow_minutes(g, origin, goal)
    dijk_nodes = nx.shortest_path(g, origin, goal, weight="free_min")

    sub = corridor_subgraph(g, origin, goal, slack=1.20 if base < 14 else 1.12, extra_min=1.5)
    t_fn, d_fn = _delay_fns(day_type, weather)
    agent = RoutingMDPAgent(sub, goal, traffic_fn=t_fn, delay_fn=d_fn)
    start = TinaztepeMDPState(origin, hour * 60, "car")
    agent.value_iteration(start, horizon_min=max(45.0, base * 3.0))
    actions = agent.extract_policy(start, max_steps=3000)

    nodes = [origin] + [a.target for a in actions]
    coords: List[Tuple[float, float]] = []
    dist_km = 0.0
    for u, a in zip(nodes, actions):
        seg = _edge_coords_car(sub, u, a.target, a.edge_key)
        coords.extend(seg if not coords else seg[1:])
        dist_km += sub[u][a.target][a.edge_key]["length_km"]

    base_coords: List[Tuple[float, float]] = []
    for u, v in zip(dijk_nodes, dijk_nodes[1:]):
        bk = min(g[u][v], key=lambda k: g[u][v][k]["free_min"])
        seg = _edge_coords_car(g, u, v, bk)
        base_coords.extend(seg if not base_coords else seg[1:])

    exp_min = agent.compute_value(start)[0]
    base_exp = _evaluate_dijkstra_path(agent, g, dijk_nodes, hour * 60, "car")
    steps = [
        f"Hedef kapı: {gate_label} (Batı Kapısı metro çalışması nedeniyle kapalı)",
        f"Toplam mesafe: {dist_km:.1f} km ({len(actions)} yol segmenti)",
        f"Trafiksiz (serbest akış) süre: {base:.1f} dk",
        f"Beklenen trafik & şantiye gecikmesi: +{max(0.0, exp_min - base):.1f} dk ({day_type}, {int(hour):02d}:00, {weather})",
        f"Klasik Dijkstra rotası bu saatte: {base_exp:.1f} dk | MDP önerisi: {exp_min:.1f} dk",
    ]
    return RouteResult(
        "car", hour, day_type, weather, gate_label, exp_min, base, base_exp,
        round(dist_km, 2), coords, base_coords, [], steps,
    )


def _plan_transit_gate(lat: float, lon: float, hour: float, day_type: str,
                       weather: str, gate_key: str) -> RouteResult:
    gate_label, glat, glon = TINAZTEPE_GATES[gate_key]
    gtfs_day = day_type if day_type in ("weekday", "saturday", "sunday") else "weekday"
    key = f"patterns_{gtfs_day}"
    if key not in _cache:
        _cache[key] = load_patterns(GTFS_ROOT, gtfs_day)
    g = build_transit_graph(_cache[key], int(hour))
    origin = attach_point(g, lat, lon, goal=False)
    goal = attach_point(g, glat, glon, goal=True)
    try:
        base = nx.shortest_path_length(g, origin, goal, weight="free_min")
        dijk_nodes = nx.shortest_path(g, origin, goal, weight="free_min")
    except nx.NetworkXNoPath:
        raise ValueError(f"Bu saatte {gate_label} için toplu taşıma bağlantısı bulunamadı.")

    sub = corridor_subgraph(g, origin, goal, slack=1.15, extra_min=3.0)
    t_fn, d_fn = _delay_fns(day_type, weather)
    agent = RoutingMDPAgent(sub, goal, traffic_fn=t_fn, delay_fn=d_fn)
    start = TinaztepeMDPState(origin, hour * 60, "transit")
    agent.value_iteration(start, horizon_min=max(60.0, base * 2.0 + 30.0))
    actions = agent.extract_policy(start, max_steps=3000)

    nodes = [origin] + [a.target for a in actions]
    coords = [(sub.nodes[n]["lat"], sub.nodes[n]["lon"]) for n in nodes]
    base_coords = [(g.nodes[n]["lat"], g.nodes[n]["lon"]) for n in dijk_nodes]
    steps, lines = _summarize_transit_steps(sub, nodes, actions, gate_label)
    exp_min = agent.compute_value(start)[0]
    base_exp = _evaluate_dijkstra_path(agent, g, dijk_nodes, hour * 60, "transit")
    return RouteResult(
        "transit", hour, day_type, weather, gate_label, exp_min, base, base_exp,
        0.0, coords, base_coords, lines, steps,
    )


def plan_car(lat: float, lon: float, hour: float, day_type: str = "weekday",
             weather: str = "clear", gate: str = "auto") -> RouteResult:
    """Araba ile açık kampüs girişlerinden en hızlısına (veya seçilen kapıya) rota."""
    gates = list(TINAZTEPE_GATES.keys()) if gate == "auto" else [gate]
    if any(k not in TINAZTEPE_GATES for k in gates):
        raise ValueError(f"Geçersiz kapı: {gate}. Seçenekler: 'auto', 'dogu', 'ust'.")
    results = [_plan_car_gate(lat, lon, hour, day_type, weather, k) for k in gates]
    return min(results, key=lambda r: r.expected_min)


def plan_transit(lat: float, lon: float, hour: float, day_type: str = "weekday",
                 weather: str = "clear", gate: str = "auto") -> RouteResult:
    """ESHOT + İZBAN + Metro + Tramvay ile açık kapılardan en hızlısına rota."""
    gates = list(TINAZTEPE_GATES.keys()) if gate == "auto" else [gate]
    if any(k not in TINAZTEPE_GATES for k in gates):
        raise ValueError(f"Geçersiz kapı: {gate}. Seçenekler: 'auto', 'dogu', 'ust'.")
    results: List[RouteResult] = []
    last_err = None
    for k in gates:
        try:
            results.append(_plan_transit_gate(lat, lon, hour, day_type, weather, k))
        except ValueError as e:
            last_err = e
    if not results:
        raise last_err or ValueError("Toplu taşıma bağlantısı bulunamadı.")
    return min(results, key=lambda r: r.expected_min)


def plan_route(lat: float, lon: float, hour: float, day_type: str = "weekday",
               mode: str = "car", weather: str = "clear", gate: str = "auto") -> RouteResult:
    """Arayüzün çağıracağı genel fonksiyon (mode: 'car'|'transit', gate: 'auto'|'dogu'|'ust')."""
    if mode == "car":
        return plan_car(lat, lon, hour, day_type, weather, gate)
    if mode == "transit":
        return plan_transit(lat, lon, hour, day_type, weather, gate)
    raise ValueError("mode 'car' veya 'transit' olmalıdır.")


if __name__ == "__main__":
    import time
    places = [("Bornova", 38.4660, 27.2150), ("Konak", 38.4189, 27.1287),
              ("Karşıyaka", 38.4592, 27.1100), ("Gaziemir", 38.3190, 27.1330)]
    for name, la, lo in places:
        for mode in ("car", "transit"):
            t = time.time()
            try:
                r = plan_route(la, lo, 8, "weekday", mode, "clear", "auto")
                extra = f" | hatlar: {', '.join(r.lines)}" if r.lines else f" | {r.distance_km} km"
                print(f"{name:10s} {mode:7s} 08:00 [{r.entry_gate}] MDP={r.expected_min:5.1f} dk | "
                      f"Dijkstra={r.baseline_expected_min:5.1f} dk ({time.time()-t:4.1f}s){extra}",
                      flush=True)
                if mode == "transit":
                    for st in r.steps:
                        print("   -", st, flush=True)
            except ValueError as e:
                print(f"{name:10s} {mode:7s} hata: {e}", flush=True)
