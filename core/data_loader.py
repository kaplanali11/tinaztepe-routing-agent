"""Buca ve tüm İzmir yol ağı ile GTFS toplu taşıma verilerini okuma ve doğrulama katmanı (K1).

Hem hızlı prototip Buca veri setini (`izmir_drive_graph.graphml`, `gtfs_buca/`)
hem de tam kentsel İzmir veri setini (`izmir_full_drive.graphml`, `gtfs_izmir/`)
geriye dönük uyumlu şekilde destekler.
"""
from __future__ import annotations

import os
import networkx as nx
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")

BUCA_GRAPH_PATH = os.path.join(DATA_DIR, "izmir_drive_graph.graphml")
FULL_GRAPH_PATH = os.path.join(DATA_DIR, "izmir_full_drive.graphml")
BUCA_GTFS_DIR = os.path.join(DATA_DIR, "gtfs_buca")
IZMIR_GTFS_DIR = os.path.join(DATA_DIR, "gtfs_izmir")
IZUM_PROFILE_PATH = os.path.join(DATA_DIR, "izum_calibrated_profile.json")

TRANSIT_SOURCES = ("eshot", "izban", "metro", "tram")


def load_or_create_graph(graph_path: str = BUCA_GRAPH_PATH) -> nx.MultiDiGraph:
    """Buca sürüş yol ağını yerel GraphML dosyasından yükler; yoksa OSM'den çeker."""
    if os.path.exists(graph_path):
        return nx.read_graphml(graph_path)

    import osmnx as ox  # Sadece ilk kez internetten indirirken gerekir

    G = ox.graph_from_place("Buca, Izmir, Turkey", network_type="drive")
    G = ox.add_edge_speeds(G)
    G = ox.add_edge_travel_times(G)
    os.makedirs(os.path.dirname(graph_path), exist_ok=True)
    ox.save_graphml(G, graph_path)
    return G


def load_full_izmir_graph(graph_path: str = FULL_GRAPH_PATH) -> nx.MultiDiGraph:
    """Tüm kentsel İzmir sürüş yol ağını (`izmir_full_drive.graphml`) yükler."""
    if not os.path.exists(graph_path):
        raise FileNotFoundError(
            f"Tam İzmir yol ağı bulunamadı ({graph_path}). "
            "İndirmek için: python scripts/download_izmir_graph.py"
        )
    return nx.read_graphml(graph_path)


def load_gtfs_stops(source: str = "buca") -> pd.DataFrame:
    """Seçilen kaynağa göre GTFS durak verilerini (`stops.txt`) DataFrame olarak döndürür.

    Args:
        source: "buca" (varsayılan), "izmir" (tüm kaynaklar) veya
                "eshot" | "izban" | "metro" | "tram".
    """
    cols = ["stop_id", "stop_name", "stop_lat", "stop_lon"]
    src = source.lower().strip()

    if src == "buca":
        stops_file = os.path.join(BUCA_GTFS_DIR, "stops.txt")
        if not os.path.exists(stops_file):
            return pd.DataFrame(columns=cols)
        df = pd.read_csv(stops_file, dtype={"stop_id": str})
        df["source"] = "buca"
        return df

    targets = TRANSIT_SOURCES if src == "izmir" else (src,)
    frames = []
    for item in targets:
        stops_file = os.path.join(IZMIR_GTFS_DIR, item, "stops.txt")
        if os.path.exists(stops_file):
            part = pd.read_csv(stops_file, dtype={"stop_id": str})
            part["source"] = item
            frames.append(part)

    if not frames:
        return pd.DataFrame(columns=cols + ["source"])
    return pd.concat(frames, ignore_index=True)


def verify_data_pipeline() -> dict:
    """Projedeki tüm yol ağı, GTFS ve İZUM trafik veri katmanlarını doğrular."""
    summary = {"graphs": {}, "gtfs_stops": {}, "izum_profile": os.path.exists(IZUM_PROFILE_PATH)}

    for label, path in (("buca_drive", BUCA_GRAPH_PATH), ("izmir_full_drive", FULL_GRAPH_PATH)):
        if os.path.exists(path):
            g = nx.read_graphml(path)
            summary["graphs"][label] = {
                "nodes": g.number_of_nodes(),
                "edges": g.number_of_edges(),
                "size_mb": round(os.path.getsize(path) / (1024 * 1024), 2),
            }
        else:
            summary["graphs"][label] = None

    buca_stops = load_gtfs_stops("buca")
    summary["gtfs_stops"]["buca"] = len(buca_stops)
    for src in TRANSIT_SOURCES:
        summary["gtfs_stops"][src] = len(load_gtfs_stops(src))

    return summary


if __name__ == "__main__":
    print("=== Tınaztepe Rotalama Ajanı — Veri Katmanı Kontrolü (K1) ===")
    report = verify_data_pipeline()

    for name, info in report["graphs"].items():
        if info:
            print(f"[OK] Yol Grafı ({name}): {info['nodes']:,} düğüm, {info['edges']:,} kenar ({info['size_mb']} MB)")
        else:
            print(f"[EKSİK] Yol Grafı ({name}) bulunamadı.")

    for src, count in report["gtfs_stops"].items():
        status = "OK" if count > 0 else "EKSİK"
        print(f"[{status}] GTFS Durakları ({src.upper()}): {count:,} durak")

    izum_status = "OK" if report["izum_profile"] else "EKSİK"
    print(f"[{izum_status}] İBB İZUM Trafik/Kaza Profili: {IZUM_PROFILE_PATH}")