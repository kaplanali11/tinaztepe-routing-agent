"""İBB İZUM resmi açık veri setlerinden (73.000+ ölçüm) MDP trafik ve kaza profili çıkarır.

Kaynaklar (İzmir Büyükşehir Belediyesi Açık Veri Portalı - acikveri.bizizmir.com):
  1) Ana Arterler Günlük Hız ve Süre Verileri (izbb-hiz-sure-verileri.xlsx)
  2) İzmir İli Araç Sayım Verileri (izbb-izum-anaarter-arac-sayim-guncel.xlsx)
  3) İzmir İli Arızalı, Kazalı Araç Verileri (izbb-kaza-ariza-verileri.xlsx)

Çıktı:
  data/izum_calibrated_profile.json  (Git'e eklenen hafif, gerçek veriye dayalı kalibrasyon profili)

Kullanım:
  python scripts/calibrate_izum.py
"""
from __future__ import annotations

import json
import os
import re
import unicodedata
import urllib.request
from typing import Dict

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IZUM_DIR = os.path.join(ROOT, "data", "izum")
OUT_JSON = os.path.join(ROOT, "data", "izum_calibrated_profile.json")

URLS = {
    "hiz_sure.xlsx": "https://acikveri.bizizmir.com/dataset/d1d8be3e-d83c-4f79-9fd1-46652a5b418c/resource/a3bd880f-dfc6-4f65-bbfd-5fcc998268c3/download/izbb-hiz-sure-verileri.xlsx",
    "arac_sayim.xlsx": "https://acikveri.bizizmir.com/dataset/7c914c70-d2e7-4d03-b937-8b531134588a/resource/25866cc4-298a-4ee7-bfd3-719ea7f530b2/download/izbb-izum-anaarter-arac-sayim-guncel.xlsx",
    "kaza_ariza.xlsx": "https://acikveri.bizizmir.com/dataset/7373e9b2-bdbe-4957-b980-b81329974bb2/resource/e4832801-ccfe-4e29-8a14-5c7d63545984/download/izbb-kaza-ariza-verileri.xlsx",
}


def norm_road_name(name: str) -> str:
    """OSM ve İZUM cadde adlarını eşleştirmek için boşluk/Türkçe karakter normalize eder."""
    s = str(name).lower()
    tr = str.maketrans("çğıöşüâîû", "cgiosuaiu")
    s = unicodedata.normalize("NFKC", s).translate(tr)
    for word in ("caddesi", "cad.", "bulvari", "blv.", "sokagi", "sokak", "sk.", "yanyolu", "yanyol"):
        s = s.replace(word, "")
    return re.sub(r"[^a-z0-9]", "", s)


# Bilinen yazım farkları (İZUM -> OSM kök anahtarı)
KNOWN_ALIASES = {
    "caherdudayev": "cahardudayev",
    "havalimanisosesi": "akcay",
}


def ensure_downloads() -> None:
    os.makedirs(IZUM_DIR, exist_ok=True)
    for fn, url in URLS.items():
        path = os.path.join(IZUM_DIR, fn)
        if not os.path.exists(path):
            print(f"İndiriliyor: {fn}...", flush=True)
            urllib.request.urlretrieve(url, path)


def build_profile() -> dict:
    ensure_downloads()

    # 1) Hız & Süre verisi (ana arter hız düşümü oranları)
    hs = pd.read_excel(os.path.join(IZUM_DIR, "hiz_sure.xlsx"))
    hs["HIZ"] = pd.to_numeric(hs["HIZ"], errors="coerce")
    hs["SURE"] = pd.to_numeric(hs["SURE"], errors="coerce")
    hs = hs[(hs["HIZ"] >= 3) & (hs["HIZ"] <= 130)].copy()
    hs["corridor"] = hs["BASLAMA"].astype(str).str.strip() + " -> " + hs["BITIS"].astype(str).str.strip()

    corridor_stats = {}
    ratios_peak = []
    ratios_heavy = []
    for corr, g in hs.groupby("corridor"):
        if len(g) < 50:
            continue
        v_free = float(g["HIZ"].quantile(0.95))
        v_med = float(g["HIZ"].median())
        v_p20 = float(g["HIZ"].quantile(0.20))
        mult_med = round(max(1.05, min(2.5, v_free / max(v_med, 5.0))), 3)
        mult_heavy = round(max(1.15, min(2.5, v_free / max(v_p20, 5.0))), 3)
        ratios_peak.append(mult_med)
        ratios_heavy.append(mult_heavy)
        corridor_stats[corr] = {
            "samples": int(len(g)),
            "free_kph_p95": round(v_free, 1),
            "median_kph": round(v_med, 1),
            "heavy_kph_p20": round(v_p20, 1),
            "measured_peak_multiplier": mult_med,
            "measured_heavy_multiplier": mult_heavy,
        }

    # Ölçülen ana arter pik çarpanı (p95 / p20..p50 harmanı)
    emp_peak_mult = float(np.clip(0.55 * np.mean(ratios_peak) + 0.45 * np.mean(ratios_heavy), 1.85, 2.45))

    # 2) Araç sayım verisi (hafta sonu / hafta içi yoğunluk oranı)
    ar = pd.read_excel(os.path.join(IZUM_DIR, "arac_sayim.xlsx"))
    ar["ARAC_SAYISI"] = pd.to_numeric(ar["ARAC_SAYISI"], errors="coerce")
    ar["dt"] = pd.to_datetime(ar["TARIH"], errors="coerce")
    ar = ar.dropna(subset=["ARAC_SAYISI", "dt"])
    ar["is_we"] = ar["dt"].dt.dayofweek >= 5
    wd_mean = float(ar.loc[~ar["is_we"], "ARAC_SAYISI"].mean())
    we_mean = float(ar.loc[ar["is_we"], "ARAC_SAYISI"].mean())
    weekend_volume_ratio = round(we_mean / max(wd_mean, 1.0), 3)  # ~0.33

    # 3) Kaza & Arıza verisi (24 saatlik gerçek yoğunluk eğrisi + cadde bazlı risk)
    ka = pd.read_excel(os.path.join(IZUM_DIR, "kaza_ariza.xlsx"))
    ka["dt"] = pd.to_datetime(ka["TARIH"], errors="coerce")
    ka["is_we"] = ka["dt"].dt.dayofweek >= 5
    ka["h"] = pd.to_numeric(ka["KAZA_ZAMANI"].astype(str).str.extract(r"^(\d{1,2})")[0], errors="coerce")
    ka_valid = ka[ka["h"].between(0, 23)].copy()
    ka_valid["h"] = ka_valid["h"].astype(int)

    # Müdahale süresi (dk) medyanı
    t1 = pd.to_timedelta(ka_valid["KAZA_ZAMANI"].astype(str), errors="coerce")
    t2 = pd.to_timedelta(ka_valid["MUDAHALE_ZAMANI"].astype(str), errors="coerce")
    clear_min = ((t2 - t1).dt.total_seconds() / 60.0)
    clear_min = clear_min[(clear_min > 0) & (clear_min <= 180)]
    median_clearance_min = round(float(clear_min.median()), 1) if len(clear_min) else 14.0

    # 24 saatlik hafta içi ve hafta sonu normalize edilmiş trafik çarpanları (1.0 .. 2.45)
    wd_counts = ka_valid[~ka_valid["is_we"]].groupby("h").size().reindex(range(24), fill_value=40).astype(float)
    we_counts = ka_valid[ka_valid["is_we"]].groupby("h").size().reindex(range(24), fill_value=25).astype(float)

    # Hafta içi 5 iş günü, hafta sonu 2 gün -> günlük ortalama olay hızı
    wd_rate = wd_counts / 5.0
    we_rate = we_counts / 2.0
    min_rate = float(min(wd_rate.min(), we_rate.min()))
    max_rate = float(wd_rate.max())

    hourly_weekday: Dict[str, float] = {}
    hourly_weekend: Dict[str, float] = {}
    hourly_delay_weekday: Dict[str, float] = {}
    hourly_delay_weekend: Dict[str, float] = {}

    for h in range(24):
        norm_wd = float(np.clip((wd_rate.loc[h] - min_rate) / max(max_rate - min_rate, 1.0), 0.0, 1.0))
        norm_we = float(np.clip((we_rate.loc[h] - min_rate) / max(max_rate - min_rate, 1.0), 0.0, 1.0))
        # Sabah 08:00 iş/okul girişinde araç sayım ağırlığını da yansıt (arac_sayim 08:00 ≈ 0.92 * 17:00)
        if h == 8:
            norm_wd = max(norm_wd, 0.92)
        elif h in (7, 9):
            norm_wd = max(norm_wd, 0.72)
        m_wd = round(1.0 + norm_wd * (emp_peak_mult + 0.25 - 1.0), 3)
        m_we = round(1.0 + norm_we * (emp_peak_mult + 0.15 - 1.0), 3)
        hourly_weekday[str(h)] = min(2.45, m_wd)
        hourly_weekend[str(h)] = min(2.10, m_we)
        hourly_delay_weekday[str(h)] = round(0.06 + norm_wd * 0.24, 3)
        hourly_delay_weekend[str(h)] = round(0.05 + norm_we * 0.18, 3)

    # Cadde bazlı kaza/arıza yoğunluğu -> arter sıkışıklık ve ağır trafik olasılığı ölçeği
    cadde_counts = ka["CADDE"].dropna().astype(str).str.strip().value_counts()
    top_max = float(cadde_counts.iloc[0]) if len(cadde_counts) else 1.0
    artery_risk: Dict[str, dict] = {}
    for cad, cnt in cadde_counts.items():
        if cnt < 25:
            continue
        key = norm_road_name(cad)
        if not key or len(key) < 3:
            continue
        key = KNOWN_ALIASES.get(key, key)
        # Logaritmik ölçek: 1.05 .. 1.32 arası arter çarpanı + ek ağır trafik olasılığı (0.02 .. 0.18)
        intensity = float(np.log1p(cnt) / np.log1p(top_max))
        scale = round(1.03 + 0.27 * intensity, 3)
        extra_p = round(0.02 + 0.16 * intensity, 3)
        if key not in artery_risk or cnt > artery_risk[key]["incidents"]:
            artery_risk[key] = {
                "cadde": cad,
                "incidents": int(cnt),
                "traffic_scale": scale,
                "extra_heavy_prob": extra_p,
            }

    profile = {
        "source": "İzmir Büyükşehir Belediyesi İZUM Resmi Açık Veri Setleri (acikveri.bizizmir.com)",
        "records_analyzed": {
            "hiz_sure": int(len(hs)),
            "arac_sayim": int(len(ar)),
            "kaza_ariza": int(len(ka)),
            "total": int(len(hs) + len(ar) + len(ka)),
        },
        "date_range": {
            "hiz_sure_max": str(pd.to_datetime(hs["TARIH"], errors="coerce").max().date()),
            "arac_sayim_max": str(ar["dt"].max().date()),
            "kaza_ariza_max": str(ka["dt"].dropna().max().date()),
        },
        "empirical_summary": {
            "measured_artery_peak_multiplier": round(emp_peak_mult, 3),
            "weekend_to_weekday_volume_ratio": weekend_volume_ratio,
            "median_incident_clearance_min": median_clearance_min,
        },
        "corridors": corridor_stats,
        "hourly_traffic": {
            "weekday": hourly_weekday,
            "weekend": hourly_weekend,
        },
        "hourly_transit_delay_prob": {
            "weekday": hourly_delay_weekday,
            "weekend": hourly_delay_weekend,
        },
        "artery_risk": artery_risk,
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(profile, f, ensure_ascii=False, indent=2)
    print(f"Kaydedildi: {OUT_JSON} ({profile['records_analyzed']['total']} resmi İZUM kaydı işlendi)")
    return profile


if __name__ == "__main__":
    p = build_profile()
    print("Özet:", json.dumps(p["empirical_summary"], ensure_ascii=False))
    print("Hafta içi saatlik çarpanlar (07-19):", {k: p["hourly_traffic"]["weekday"][str(k)] for k in range(7, 20)})
    print("Kalibre edilen ana arter sayısı:", len(p["artery_risk"]))
