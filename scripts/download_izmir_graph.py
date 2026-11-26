"""Tüm İzmir metropol alanı için sürüş yol ağı indirici (OSMnx).

Kullanım:  python scripts/download_izmir_graph.py
Çıktı   :  data/izmir_full_drive.graphml  (büyük dosya, GitHub'a eklenmez)
"""
import os
import osmnx as ox

# Kentsel İzmir (Urla-Menderes-Çiğli-Karşıyaka-Bornova-Buca-Gaziemir kuşağı)
NORTH, SOUTH, EAST, WEST = 38.56, 38.20, 27.40, 26.85
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "data", "izmir_full_drive.graphml")

if __name__ == "__main__":
    ox.settings.use_cache = True
    ox.settings.timeout = 900
    print("İzmir sürüş ağı indiriliyor (birkaç dakika sürebilir)...", flush=True)
    g = ox.graph_from_bbox((WEST, SOUTH, EAST, NORTH), network_type="drive")
    g = ox.add_edge_speeds(g)
    g = ox.add_edge_travel_times(g)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    ox.save_graphml(g, OUT)
    print(f"Kaydedildi: {OUT}\nDüğüm: {len(g.nodes)}  Kenar: {len(g.edges)}", flush=True)

