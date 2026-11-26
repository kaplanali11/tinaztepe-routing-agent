"""Tüm İzmir GTFS (ESHOT, İZBAN, Metro, Tramvay) ve yol ağı indirici.

Kullanım:
    python scripts/download_gtfs.py          # tüm toplu taşıma GTFS verilerini indirir
"""
import os
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GTFS_DIR = os.path.join(ROOT, "data", "gtfs_izmir")

FEEDS = {
    "eshot": "https://www.eshot.gov.tr/gtfs/bus-eshot-gtfs.zip",
    "izban": "https://www.izban.com.tr/gtfs/rail-izban-gtfs.zip",
    "metro": "https://www.izmirmetro.com.tr/gtfs/rail-metro-gtfs.zip",
    "tram": "https://www.tramizmir.com/gtfs/rail-tramizmir-gtfs.zip",
}

if __name__ == "__main__":
    os.makedirs(GTFS_DIR, exist_ok=True)
    for name, url in FEEDS.items():
        zpath = os.path.join(GTFS_DIR, f"{name}.zip")
        out = os.path.join(GTFS_DIR, name)
        print(f"İndiriliyor: {name} ({url})...", flush=True)
        urllib.request.urlretrieve(url, zpath)
        os.makedirs(out, exist_ok=True)
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(out)
        print(f"  -> {out} hazır.", flush=True)

