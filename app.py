"""Tınaztepe Akıllı Rotalama Ajanı: Streamlit + Folium arayüzü (K3).

Planlama mantığının tamamı core.planner.plan_route() içindedir (K2); bu dosya yalnızca arayüzdür.

Çalıştırma:
    python scripts/download_izmir_graph.py   # bir kez
    python scripts/download_gtfs.py          # bir kez
    streamlit run app.py
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta

import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from core.campus import ACTIVE_GATES, CAMPUS_CENTER, CLOSED_GATES
from core.planner import GTFS_ROOT, ROAD_PATH, plan_route

st.set_page_config(page_title="Tınaztepe Akıllı Rotalama Ajanı", page_icon="🧭", layout="wide")

# Hazır başlangıç noktaları (koordinatlar ESHOT GTFS durak konumlarından)
PRESETS = {
    "Şirinyer Aktarma Merkezi": (38.3903, 27.1488),
    "Buca Belediye Sarayı": (38.3905, 27.1632),
    "Buca Kooperatif Meydan": (38.3678, 27.1875),
    "Adatepe": (38.3852, 27.1853),
    "Evka-1 Pazaryeri": (38.3990, 27.1979),
    "Kozağaç": (38.3768, 27.1696),
    "Göksu": (38.3663, 27.1527),
    "Kemer Aktarma Merkezi": (38.4216, 27.1567),
    "Üçyol Metro": (38.4058, 27.1211),
    "Konak": (38.4189, 27.1287),
    "Halkapınar Metro": (38.4330, 27.1693),
    "Bornova": (38.4660, 27.2150),
    "Karşıyaka": (38.4592, 27.1100),
    "Gaziemir": (38.3190, 27.1330),
}
MAP_PICK = "📍 Haritadan seç (haritaya tıkla)"
DAYS = {"Hafta içi": "weekday", "Cumartesi": "saturday", "Pazar": "sunday"}
WEATHER = {"Açık": "clear", "Yağmurlu": "rain", "Fırtına / sağanak": "storm"}
GATE_CHOICES = {"Otomatik (en hızlı açık kapı)": "auto"} | {g.label: k for k, g in ACTIVE_GATES.items()}
MODES = {"Araba": "car", "Toplu taşıma": "transit", "İkisini karşılaştır": "both"}
MODE_TR = {"car": "Araba", "transit": "Toplu taşıma"}
GATE_SHORT = {"hukuk": "Hukuk", "ust": "Üst/Doğu"}
COLOR = {"mdp": "#1f6feb", "baseline": "#d1242f"}


def _missing_data() -> list[str]:
    missing = []
    if not os.path.exists(ROAD_PATH):
        missing.append("python scripts/download_izmir_graph.py")
    if not os.path.isdir(GTFS_ROOT):
        missing.append("python scripts/download_gtfs.py")
    return missing


@st.cache_data(show_spinner=False, max_entries=64)
def run_planner(lat: float, lon: float, hour: float, day_type: str, mode: str,
                weather: str, gate: str) -> dict:
    """plan_route sonucunu sözlük olarak önbelleğe alır (aynı sorgu ikinci kez hesaplanmaz)."""
    return plan_route(lat, lon, hour=hour, day_type=day_type, mode=mode,
                      weather=weather, gate=gate).to_dict()


missing = _missing_data()
if missing:
    st.error("Veri dosyaları bulunamadı. Proje kökünde şu komutları çalıştırın:\n\n"
             + "\n".join(f"    {c}" for c in missing))
    st.stop()

# --------------------------------------------------------------------------- #
# Yan panel
# --------------------------------------------------------------------------- #
st.sidebar.title("🧭 Rota ayarları")
start_choice = st.sidebar.selectbox("Başlangıç noktası", [MAP_PICK] + list(PRESETS), index=1)
st.session_state.setdefault("clicked", None)
if start_choice == MAP_PICK:
    origin = st.session_state.clicked
    st.sidebar.caption("Haritada bir noktaya tıkla." if origin is None
                       else f"Seçilen nokta: {origin[0]:.5f}, {origin[1]:.5f}")
else:
    origin = PRESETS[start_choice]

now = datetime.now()
default_dep = (now + timedelta(minutes=15 - now.minute % 15)).time().replace(second=0, microsecond=0)
dep_t = st.sidebar.time_input("Yola çıkış saati", value=default_dep, step=900)
day_label = st.sidebar.radio("Gün", list(DAYS), index=0 if now.weekday() < 5 else (1 if now.weekday() == 5 else 2),
                             horizontal=True)
mode_label = st.sidebar.radio("Ulaşım türü", list(MODES), horizontal=True)
weather_label = st.sidebar.selectbox("Hava durumu", list(WEATHER))
gate_label = st.sidebar.selectbox("Kampüs girişi", list(GATE_CHOICES))
go = st.sidebar.button("Rotayı hesapla", type="primary", width="stretch", disabled=origin is None)

st.sidebar.divider()
st.sidebar.caption(
    "Kampüse yalnızca iki açık kapıdan girilir: **Hukuk Fakültesi Kapısı** ve **Üst/Doğu Kapısı**. "
    "Batı Kapısı Buca Metrosu inşaatı nedeniyle kapalıdır."
)
st.sidebar.caption("Veri: OpenStreetMap yol ağı · ESHOT, İZBAN, Metro, Tramvay GTFS · İBB İZUM trafik ölçümleri")

hour = dep_t.hour + dep_t.minute / 60
day_type = DAYS[day_label]
weather = WEATHER[weather_label]
gate = GATE_CHOICES[gate_label]
mode = MODES[mode_label]

# --------------------------------------------------------------------------- #
# Hesaplama
# --------------------------------------------------------------------------- #
st.title("Tınaztepe Akıllı Rotalama Ajanı")
st.caption("İzmir'in herhangi bir noktasından DEÜ Tınaztepe Kampüsü'ne, trafik ve sefer gecikmesi "
           "belirsizliği altında **beklenen varış süresini en aza indiren** MDP rotası; klasik Dijkstra ile "
           "karşılaştırmalı.")

if go and origin is not None:
    modes = ["car", "transit"] if mode == "both" else [mode]
    results, errors = {}, {}
    with st.spinner("Ajan MDP'yi çözüyor (ilk sorguda yol ağı yüklenir, biraz sürebilir)…"):
        for m in modes:
            try:
                results[m] = run_planner(origin[0], origin[1], hour, day_type, m, weather, gate)
            except ValueError as e:
                errors[m] = str(e)
    st.session_state.results = results
    st.session_state.errors = errors
    st.session_state.query = dict(origin=origin, time=dep_t.strftime("%H:%M"), day=day_label,
                                  weather=weather_label)

results: dict = st.session_state.get("results", {})
errors: dict = st.session_state.get("errors", {})

# --------------------------------------------------------------------------- #
# Harita
# --------------------------------------------------------------------------- #
col_map, col_info = st.columns([3, 2], gap="medium")

with col_map:
    fmap = folium.Map(location=list(CAMPUS_CENTER), zoom_start=13, control_scale=True, tiles="OpenStreetMap")
    for g in ACTIVE_GATES.values():
        folium.Marker([g.lat, g.lon], tooltip=f"Açık giriş: {g.label}",
                      icon=folium.Icon(color="darkgreen", icon="door-open", prefix="fa")).add_to(fmap)
    for g in CLOSED_GATES.values():
        folium.Marker([g.lat, g.lon], tooltip=f"Kapalı: {g.label}",
                      icon=folium.Icon(color="red", icon="ban", prefix="fa")).add_to(fmap)
    if origin:
        folium.Marker(origin, tooltip="Başlangıç",
                      icon=folium.Icon(color="green", icon="play", prefix="fa")).add_to(fmap)

    show_baseline = True
    if results:
        show_baseline = st.checkbox("Klasik Dijkstra rotasını da göster", value=True)
        bounds = []
        for m, r in results.items():
            dash = None if m == "car" else "1 0"
            if show_baseline and r["baseline_coords"]:
                folium.PolyLine(r["baseline_coords"], color=COLOR["baseline"], weight=4, opacity=0.8,
                                dash_array="8 6",
                                tooltip=f"Klasik Dijkstra ({MODE_TR[m]}): {r['baseline_expected_min']:.1f} dk"
                                ).add_to(fmap)
            if r["coords"]:
                folium.PolyLine(r["coords"], color=COLOR["mdp"] if m == "car" else "#8250df",
                                weight=6, opacity=0.85, dash_array=dash,
                                tooltip=f"MDP ajanı ({MODE_TR[m]}): {r['expected_min']:.1f} dk").add_to(fmap)
                bounds += r["coords"]
        if bounds:
            lats, lons = [p[0] for p in bounds], [p[1] for p in bounds]
            fmap.fit_bounds([[min(lats), min(lons)], [max(lats), max(lons)]], padding=(20, 20))

    out = st_folium(fmap, height=620, use_container_width=True, returned_objects=["last_clicked"], key="map")
    if start_choice == MAP_PICK and out and out.get("last_clicked"):
        c = (out["last_clicked"]["lat"], out["last_clicked"]["lng"])
        if c != st.session_state.clicked:
            st.session_state.clicked = c
            st.rerun()
    st.caption("🔵 MDP ajanı (araba) · 🟣 MDP ajanı (toplu taşıma) · 🔴 kesikli: klasik Dijkstra · "
               "🟩 açık kapı · 🟥 kapalı kapı")

# --------------------------------------------------------------------------- #
# Sonuç paneli
# --------------------------------------------------------------------------- #
with col_info:
    for m, msg in errors.items():
        st.warning(f"{MODE_TR[m]}: {msg}")

    if not results:
        if not errors:
            st.info("Soldan başlangıç noktasını, saati ve ulaşım türünü seç; **Rotayı hesapla**'ya bas.")
            st.markdown(
                "**Nasıl çalışır?**\n"
                "1. **Veri:** OSM yol ağı, ESHOT/İZBAN/Metro/Tramvay tarifeleri, İBB İZUM trafik ölçümleri.\n"
                "2. **Belirsizlik:** her yol parçası/sefer için gün ve saate göre hafif/ağır trafik, "
                "zamanında/rötarlı olasılıkları.\n"
                "3. **Karar:** MDP, geriye doğru Value Iteration ile her durumda beklenen süreyi en aza "
                "indiren eylemi seçer. Aynı model, klasik Dijkstra'nın rotasını da değerlendirir."
            )
    else:
        q = st.session_state.query
        st.caption(f"{q['day']} · {q['time']} · {q['weather']}")

        if len(results) == 2:
            best_mode = min(results, key=lambda k: results[k]["expected_min"])
            st.success(f"**Daha hızlı seçenek: {MODE_TR[best_mode]}** "
                       f"({results[best_mode]['expected_min']:.0f} dk beklenen)")
            st.dataframe(pd.DataFrame([{
                "Tür": MODE_TR[m],
                "Kapı": GATE_SHORT.get(r["gate_key"], r["gate_key"]),
                "MDP (dk)": round(r["expected_min"], 1),
                "Dijkstra (dk)": round(r["baseline_expected_min"], 1),
                "İyileşme": f"%{r['improvement_pct']:.1f}",
            } for m, r in results.items()]), hide_index=True, width="stretch")

        for m, r in results.items():
            with st.container(border=True):
                st.markdown(f"#### {MODE_TR[m]} → {r['entry_gate']}")
                c1, c2, c3 = st.columns(3)
                c1.metric("MDP beklenen süre", f"{r['expected_min']:.0f} dk",
                          delta=f"{r['expected_min'] - r['baseline_expected_min']:+.1f} dk",
                          delta_color="inverse")
                c2.metric("Klasik Dijkstra", f"{r['baseline_expected_min']:.0f} dk",
                          help="Dijkstra'nın trafiksiz en kısa süreli rotasının o saatteki beklenen süresi")
                c3.metric("İyileşme", f"%{r['improvement_pct']:.1f}")
                extra = f"Mesafe {r['distance_km']:.1f} km · " if r["distance_km"] else ""
                st.caption(f"{extra}Trafiksiz süre {r['free_flow_min']:.1f} dk · "
                           f"belirsizliğin eklediği {r['delay_min']:+.1f} dk")
                if r["lines"]:
                    st.markdown("**Hatlar:** " + " → ".join(r["lines"]))
                for step in r["steps"]:
                    st.markdown(f"- {step}")
                if r.get("traffic_source"):
                    st.caption(f"Trafik verisi: {r['traffic_source']}")

        st.download_button("Sonucu JSON olarak indir",
                           json.dumps(results, ensure_ascii=False, indent=2),
                           file_name="rota_sonucu.json", mime="application/json")
