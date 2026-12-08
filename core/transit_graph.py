"""ESHOT, İZBAN, İzmir Metro ve Tramvay GTFS verilerinden toplu taşıma grafı kurar (K2).

Graf yapısı (MDP ajanının kenar sözleşmesine uygun):
    ('S', kaynak, stop_id)  durak düğümü (yaya olarak bulunulan yer)
    ('B', desen_no, k)      aracın içi: desenin k. durağında araçtayız
    ('P', 'origin'|'goal')  kullanıcının başlangıç noktası / Tınaztepe

Kenarlar:
    S -> B(k)      mode='transit'  : hatta binme; bekleme = sefer aralığı / 2
    B(k) -> B(k+1) mode='transit'  : araç içi yolculuk (GTFS süre farkı)
    B(k) -> S(k)   mode='transfer' : inip aktarma; aktarma cezası uygulanır
    S <-> S'       mode='walk'     : 350 m içindeki duraklar arası yürüme
    P -> S, S -> P, B -> P mode='walk' : erişim ve hedefe yürüme

Moda göre baz rötar riski (MDP'nin raylı sistemleri yoğun saatte tercih edebilmesi için):
    metro : 0.03 (izole yeraltı hattı)
    tram  : 0.07 (yarı izole hat)
    izban : 0.12 (banliyö demiryolu)
    eshot : 0.22 (karayolu trafiğine açık otobüs)
"""
from __future__ import annotations

import os
import pickle
from collections import defaultdict
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np
import pandas as pd

try:
    from core.campus import in_closed_gate_zone
    from core.cost_functions import calculate_edge_cost
except ImportError:  # pragma: no cover
    from campus import in_closed_gate_zone
    from cost_functions import calculate_edge_cost

WALK_KPH = 4.5
DETOUR = 1.3             # kuş uçuşu mesafe -> gerçek yürüme mesafesi katsayısı
MAX_WAIT_MIN = 30.0
STOP_WALK_M = 350.0      # Metro/İZBAN çıkışı ile ESHOT durağı arası aktarma yürümesi
DAY_COLUMN = {"weekday": "monday", "saturday": "saturday", "sunday": "sunday"}
SOURCES = ("eshot", "izban", "metro", "tram")
SOURCE_LABEL = {"eshot": "ESHOT", "izban": "İZBAN", "metro": "Metro", "tram": "Tramvay"}
SOURCE_DELAY_RISK = {"metro": 0.03, "tram": 0.07, "izban": 0.12, "eshot": 0.22}


def _haversine_m(lat1, lon1, lat2, lon2):
    """Eş dikdörtgensel yaklaşımla metre cinsinden mesafe (vektörel)."""
    kx = 111_320.0 * np.cos(np.radians(lat1))
    return np.hypot((np.asarray(lat2) - lat1) * 110_540.0, (np.asarray(lon2) - lon1) * kx)


def _to_minutes(series: pd.Series) -> pd.Series:
    p = series.str.strip().str.split(":", expand=True).astype(int)
    return p[0] * 60 + p[1] + p[2] / 60.0


def _extract_source(folder: str, src: str, day_type: str):
    """Tek bir GTFS klasöründen (desen listesi, durak sözlüğü) çıkarır."""
    if not os.path.exists(os.path.join(folder, "stops.txt")):
        return [], {}
    col = DAY_COLUMN[day_type]
    cal = pd.read_csv(os.path.join(folder, "calendar.txt"), dtype={"service_id": str})
    sids = set(cal.loc[cal[col] == 1, "service_id"])

    trips = pd.read_csv(os.path.join(folder, "trips.txt"), dtype=str)
    trips = trips[trips.service_id.isin(sids)].copy()
    if trips.empty:
        return [], {}
    if "direction_id" not in trips:
        trips["direction_id"] = "0"
    trips["direction_id"] = trips["direction_id"].fillna("0")
    route_of = dict(zip(trips.trip_id, trips.route_id))
    dir_of = dict(zip(trips.trip_id, trips.direction_id))

    routes = pd.read_csv(os.path.join(folder, "routes.txt"), dtype=str)
    prefix = SOURCE_LABEL.get(src, src.upper())
    names: Dict[str, str] = {}
    for r in routes.itertuples():
        short = getattr(r, "route_short_name", None)
        long_n = getattr(r, "route_long_name", None)
        label = short if pd.notna(short) and str(short).strip() else (
            long_n if pd.notna(long_n) and str(long_n).strip() else r.route_id
        )
        label_s = str(label).strip()
        names[r.route_id] = label_s if prefix.lower() in label_s.lower() else f"{prefix} {label_s}"

    stops = pd.read_csv(os.path.join(folder, "stops.txt"), dtype={"stop_id": str})
    stop_info = {
        r.stop_id: (float(r.stop_lat), float(r.stop_lon), str(getattr(r, "stop_name", r.stop_id)))
        for r in stops.itertuples()
    }

    st = pd.read_csv(
        os.path.join(folder, "stop_times.txt"),
        usecols=["trip_id", "arrival_time", "departure_time", "stop_id", "stop_sequence"],
        dtype={"trip_id": str, "stop_id": str, "arrival_time": str, "departure_time": str},
    )
    st = st[st.trip_id.isin(route_of.keys())].copy()
    st["t"] = _to_minutes(st["arrival_time"].fillna(st["departure_time"]))
    st = st.sort_values(["trip_id", "stop_sequence"])
    grp = st.groupby("trip_id", sort=False)
    stops_by = grp.stop_id.agg(tuple)
    times_by = grp.t.agg(tuple)

    pats: Dict[tuple, dict] = {}
    for tid, seq in stops_by.items():
        if len(seq) < 2:
            continue
        t = np.array(times_by[tid], dtype=float)
        p = pats.setdefault((route_of[tid], dir_of[tid], seq), {"offs": [], "deps": []})
        p["offs"].append(t - t[0])
        p["deps"].append(t[0])

    patterns = []
    for (rid, did, seq), p in pats.items():
        offs = np.maximum.accumulate(np.median(np.vstack(p["offs"]), axis=0))
        patterns.append({
            "src": src, "route": rid, "name": names.get(rid, rid), "dir": did,
            "stops": seq, "offs": offs, "deps": np.sort(np.array(p["deps"])),
        })
    return patterns, {(src, k): v for k, v in stop_info.items()}


def load_patterns(gtfs_root: str, day_type: str = "weekday", use_cache: bool = True) -> dict:
    """Tüm kaynaklar (ESHOT, İZBAN, Metro, Tramvay) için desenleri yükler."""
    cache = os.path.join(gtfs_root, f"_patterns_v2_{day_type}.pkl")
    if use_cache and os.path.exists(cache):
        with open(cache, "rb") as f:
            return pickle.load(f)
    patterns: List[dict] = []
    stop_info: Dict[tuple, Tuple[float, float, str]] = {}
    for src in SOURCES:
        p, s = _extract_source(os.path.join(gtfs_root, src), src, day_type)
        patterns += p
        stop_info.update(s)
    bundle = {"patterns": patterns, "stops": stop_info}
    with open(cache, "wb") as f:
        pickle.dump(bundle, f)
    return bundle


def _add(g: nx.MultiDiGraph, u, v, **attrs) -> None:
    attrs["free_min"] = calculate_edge_cost(attrs)
    g.add_edge(u, v, **attrs)


def _walk_min(dist_m: float) -> float:
    return dist_m * DETOUR / 1000.0 / WALK_KPH * 60.0


def build_transit_graph(bundle: dict, hour: int) -> nx.MultiDiGraph:
    """Seçilen saat için tüm İzmir toplu taşıma grafını kurar."""
    g = nx.MultiDiGraph()
    onboard_at: Dict[tuple, list] = defaultdict(list)
    stop_info = bundle["stops"]
    lo, hi = hour * 60, (hour + 1) * 60
    # Kapalı kapıdan (Buca Metrosu inşaatı nedeniyle Batı Kapısı) giren hatlar devre dışı
    closed_stops = {k for k, v in stop_info.items() if in_closed_gate_zone(v[0], v[1])}

    for pi, p in enumerate(bundle["patterns"]):
        n = int(((p["deps"] >= lo) & (p["deps"] < hi)).sum())
        if n == 0:
            continue
        keys = [(p["src"], s) for s in p["stops"]]
        if any(k not in stop_info for k in keys):
            continue
        if any(k in closed_stops for k in keys):
            continue
        wait = min(30.0 / n, MAX_WAIT_MIN)
        delay_risk = SOURCE_DELAY_RISK.get(p["src"], 0.15)
        last = len(keys) - 1
        for k, key in enumerate(keys):
            lat, lon, sname = stop_info[key]
            S = ("S", key[0], key[1])
            B = ("B", pi, k)
            g.add_node(S, lat=lat, lon=lon, name=sname, kind="stop", src=key[0])
            g.add_node(B, lat=lat, lon=lon, name=sname, kind="onboard", line=p["name"], src=key[0])
            if k < last:
                _add(g, S, B, mode="transit", wait_min=wait, in_vehicle_min=0.0,
                     walk_min=0.0, delay_risk=delay_risk, line=p["name"])
                _add(g, B, ("B", pi, k + 1), mode="transit", wait_min=0.0,
                     in_vehicle_min=max(0.2, float(p["offs"][k + 1] - p["offs"][k])),
                     walk_min=0.0, delay_risk=0.0, line=p["name"])
            if k > 0:
                _add(g, B, S, mode="transfer", walk_min=0.0, wait_min=0.0,
                     in_vehicle_min=0.0, delay_risk=0.0)
                onboard_at[S].append(B)

    # Yakın duraklar arası yürüme (350 m içinde aktarma yürüyüşü)
    stops = [n for n, d in g.nodes(data=True) if d.get("kind") == "stop"]
    cell = 0.004
    grid: Dict[tuple, list] = defaultdict(list)
    for n in stops:
        d = g.nodes[n]
        grid[(int(d["lat"] / cell), int(d["lon"] / cell))].append(n)
    for n in stops:
        d = g.nodes[n]
        cx, cy = int(d["lat"] / cell), int(d["lon"] / cell)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for m in grid.get((cx + dx, cy + dy), ()):
                    if m == n:
                        continue
                    dist = float(_haversine_m(d["lat"], d["lon"],
                                              g.nodes[m]["lat"], g.nodes[m]["lon"]))
                    if dist <= STOP_WALK_M:
                        _add(g, n, m, mode="walk", walk_min=_walk_min(dist))
    g.graph["onboard_at"] = onboard_at
    g.graph["stops"] = stops
    return g


def _nearest_stops(g: nx.MultiDiGraph, lat: float, lon: float, k: int, radius_m: float):
    stops = g.graph["stops"]
    la = np.array([g.nodes[s]["lat"] for s in stops])
    lo = np.array([g.nodes[s]["lon"] for s in stops])
    dist = _haversine_m(lat, lon, la, lo)
    order = np.argsort(dist)[:k]
    return [(stops[i], float(dist[i])) for i in order if dist[i] <= radius_m]


def attach_point(g: nx.MultiDiGraph, lat: float, lon: float, goal: bool,
                 k: int = 10, radius_m: float = 900.0, strict: bool = False,
                 name: str = ""):
    """Başlangıç ('P','origin') veya hedef ('P','goal') noktasını duraklara bağlar.

    strict=True ise yarıçap genişletilmez: yalnızca radius_m içindeki duraklar bağlanır
    (kampüs kapıları için; bir kapıya sadece gerçekten o kapıya hizmet eden duraklar bağlansın).
    """
    node = ("P", "goal" if goal else "origin")
    g.add_node(node, lat=lat, lon=lon,
               name=name or ("DEÜ Tınaztepe" if goal else "Başlangıç"), kind="point")
    r = radius_m
    near = _nearest_stops(g, lat, lon, k, r)
    while not near and not strict and r <= 4000:
        r *= 2
        near = _nearest_stops(g, lat, lon, k, r)
    if not near:
        raise ValueError("Yakında toplu taşıma durağı bulunamadı.")
    for s, dist in near:
        w = _walk_min(dist)
        if goal:
            _add(g, s, node, mode="walk", walk_min=w)
            for b in g.graph["onboard_at"].get(s, ()):
                _add(g, b, node, mode="walk", walk_min=w)
        else:
            _add(g, node, s, mode="walk", walk_min=w)
    return node
