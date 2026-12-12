"""Tüm İzmir GTFS (ESHOT, İZBAN, Metro, Tramvay) ve yol ağı indirici.

Kullanım:
    python scripts/download_gtfs.py          # eksik toplu taşıma GTFS verilerini indirir
    python scripts/download_gtfs.py --force  # tüm verileri sıfırdan tekrar indirir
"""
import glob
import os
import sys
import urllib.error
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

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/zip,application/octet-stream,*/*;q=0.8",
    "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7",
}


def download_file(url: str, dest_path: str) -> None:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=60) as resp, open(dest_path, "wb") as out_file:
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            out_file.write(chunk)


def extract_flat(zip_path: str, out_dir: str) -> None:
    """ZIP içindeki .txt dosyalarını alt klasör (örn. GtfsFiles/) varsa düzleştirerek çıkarır."""
    os.makedirs(out_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            fname = os.path.basename(member.filename)
            if not fname:
                continue
            target = os.path.join(out_dir, fname)
            with zf.open(member) as src_f, open(target, "wb") as dst_f:
                dst_f.write(src_f.read())


if __name__ == "__main__":
    force = "--force" in sys.argv
    os.makedirs(GTFS_DIR, exist_ok=True)
    updated = False

    for name, url in FEEDS.items():
        zpath = os.path.join(GTFS_DIR, f"{name}.zip")
        out = os.path.join(GTFS_DIR, name)

        if not force and os.path.exists(os.path.join(out, "stops.txt")):
            print(f"Atlanıyor (zaten mevcut): {name} -> {out}", flush=True)
            continue

        print(f"İndiriliyor: {name} ({url})...", flush=True)
        try:
            download_file(url, zpath)
            extract_flat(zpath, out)
            updated = True
            print(f"  -> {out} hazır.", flush=True)
        except (urllib.error.URLError, zipfile.BadZipFile, OSError) as e:
            print(f"  [!] Uyarı: {name} indirilemedi ({e}). Diğer kaynaklara geçiliyor...", flush=True)

    if updated:
        for pkl in glob.glob(os.path.join(GTFS_DIR, "_patterns_v2_*.pkl")):
            os.remove(pkl)
            print(f"Eski önbellek temizlendi: {os.path.basename(pkl)}", flush=True)