"""HERE Traffic API v7 veya TomTom Flow API ile anlık İzmir sokak trafiğini çekip kaydeder.

Kurulum:
    Proje kökünde `.env` dosyası oluşturup (veya ortam değişkeni olarak) anahtarınızı ekleyin:
        HERE_API_KEY=sizin_here_api_anahtariniz
    (veya TOMTOM_API_KEY=sizin_tomtom_anahtariniz)

Kullanım:
    python scripts/capture_live_traffic.py            # şu anki gün/saat için snapshot çeker
    python scripts/capture_live_traffic.py weekday 8  # belirtilen gün/saat etiketiyle kaydeder
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.live_traffic import capture_live_snapshot, get_api_key, snapshot_path

if __name__ == "__main__":
    day = sys.argv[1] if len(sys.argv) > 1 else None
    hour = int(sys.argv[2]) if len(sys.argv) > 2 else None
    if not (get_api_key("HERE_API_KEY") or get_api_key("TOMTOM_API_KEY")):
        print("Bilgi: HERE_API_KEY veya TOMTOM_API_KEY bulunamadı.")
        print("Proje kökünde `.env` dosyasına `HERE_API_KEY=...` ekleyip tekrar çalıştırın.")
        print("Not: API anahtarı olmadan da sistem 72.967 resmi İBB İZUM verisiyle tam çalışır.")
        sys.exit(0)
    ov, label = capture_live_snapshot(day, hour)
    if ov is None:
        print("Canlı trafik çekilemedi:", label)
        sys.exit(1)
    from datetime import datetime
    now = datetime.now()
    eff_day = day or ("weekend" if now.weekday() >= 5 else "weekday")
    eff_hour = now.hour if hour is None else hour
    print(f"Başarılı ({label}): {len(ov)} sokak noktası -> {snapshot_path(eff_day, eff_hour)}")
