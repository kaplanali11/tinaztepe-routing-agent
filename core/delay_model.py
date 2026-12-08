"""Hibrit İzmir Trafik ve Olasılıksal Gecikme Modeli (İBB İZUM + Canlı HERE/TomTom).

Veri Katmanları (öncelik sırasıyla):
  1. Canlı / Snapshot Sokak Trafiği (`core/live_traffic.py` - HERE v7 / TomTom Flow):
     Kenarın koordinatında canlı hız veya o saate ait kayıtlı sokak snapshot'ı varsa doğrudan
     gerçek hız düşümü (`freeFlow / speed`) ve `jamFactor` kullanılır.
  2. İBB İZUM Resmi Açık Veri Kalibrasyonu (`data/izum_calibrated_profile.json`):
     72.967 resmi İBB İZUM kaydından (Ana Arter Hız/Süre, Araç Sayım ve 25.480 Kaza/Arıza kaydı)
     çıkarılan 24 saatlik hafta içi/sonu yoğunluk eğrileri ve 39 İzmir ana arterinin gerçek
     kaza/sıkışıklık risk katsayıları kullanılır.
  3. Buca Metrosu (M2) Şantiye & Yol Sınıfı Katmanı:
     İZUM ana arter kameraları dışındaki Buca içi şantiye bölgelerini ve ana arter / ara sokak
     farkını tamamlar.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from typing import Callable, Dict, Optional, Tuple

try:
    from core.cost_functions import clamp_traffic_multiplier
    from core.graph_adapter import normalize_road_key
    from core.live_traffic import TrafficOverlay, get_traffic_overlay
except ImportError:  # pragma: no cover
    from cost_functions import clamp_traffic_multiplier
    from graph_adapter import normalize_road_key
    from live_traffic import TrafficOverlay, get_traffic_overlay

WEEKDAY, WEEKEND = "weekday", "weekend"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IZUM_PROFILE_PATH = os.path.join(ROOT, "data", "izum_calibrated_profile.json")

WEATHER_FACTORS: Dict[str, Tuple[float, float]] = {
    "clear": (1.00, 1.00),
    "rain": (1.25, 1.40),
    "storm": (1.40, 1.70),
}

ROAD_CLASS_SCALE: Dict[str, float] = {
    "trunk": 1.20,
    "trunk_link": 1.20,
    "primary": 1.18,
    "primary_link": 1.18,
    "secondary": 1.10,
    "secondary_link": 1.10,
    "motorway": 1.05,
    "motorway_link": 1.15,
    "tertiary": 0.95,
    "residential": 0.85,
    "unclassified": 0.85,
    "living_street": 0.85,
}

# Buca içi lokal şantiye/kampüs yoğunluk bölgeleri (İZUM ana arter sensörlerini tamamlar)
IZMIR_HOTSPOTS = (
    (38.31, 38.36, 27.12, 27.17, 1.18),      # Gaziemir - Akçay Cd. / Sarnıç bağlantısı
    (38.380, 38.396, 27.145, 27.175, 1.25),  # Şirinyer - Dokuz Çeşmeler - Hasanağa (Buca Metro şantiyesi)
    (38.368, 38.376, 27.185, 27.200, 1.22),  # Doğuş Cd. / Hukuk kapısı çevresi
    (38.366, 38.371, 27.200, 27.216, 1.18),  # Üst kapı (Kampüs Çıkış) çevresi
    (38.40, 38.43, 27.12, 27.16, 1.15),      # Konak - Yeşildere / Varyant
    (38.44, 38.48, 27.13, 27.20, 1.15),      # Altınyol - Bayraklı / Bornova bağlantısı
)


def _load_izum_profile() -> dict:
    if os.path.exists(IZUM_PROFILE_PATH):
        try:
            with open(IZUM_PROFILE_PATH, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            pass
    return {}


_IZUM = _load_izum_profile()
_IZUM_ARTERIES: Dict[str, dict] = _IZUM.get("artery_risk", {})


def _default_traffic() -> Dict[Tuple[str, int], float]:
    """İZUM profili varsa gerçek 24 saatlik eğriyi, yoksa yedek tabloyu döndürür."""
    table: Dict[Tuple[str, int], float] = {}
    ht = _IZUM.get("hourly_traffic")
    if ht and "weekday" in ht and "weekend" in ht:
        for h in range(24):
            table[(WEEKDAY, h)] = float(ht["weekday"].get(str(h), 1.0))
            table[(WEEKEND, h)] = float(ht["weekend"].get(str(h), 1.0))
        return table

    for h in range(24):
        wd = 2.1 if h in (8, 17, 18) else (1.8 if h in (7, 9, 16, 19) else (1.35 if 10 <= h <= 15 else 1.0))
        we = 1.4 if 12 <= h <= 18 else 1.0
        table[(WEEKDAY, h)] = wd
        table[(WEEKEND, h)] = we
    return table


def _default_delay_prob() -> Dict[Tuple[str, int], float]:
    """İZUM profili varsa gerçek saatlik gecikme olasılığını döndürür."""
    hd = _IZUM.get("hourly_transit_delay_prob")
    if hd and "weekday" in hd and "weekend" in hd:
        table: Dict[Tuple[str, int], float] = {}
        for h in range(24):
            table[(WEEKDAY, h)] = float(hd["weekday"].get(str(h), 0.08))
            table[(WEEKEND, h)] = float(hd["weekend"].get(str(h), 0.06))
        return table
    return {k: round(0.08 + (m - 1.0) * 0.18, 3) for k, m in _default_traffic().items()}


def _hotspot_scale(edge: dict) -> float:
    lat, lon = edge.get("mid_lat"), edge.get("mid_lon")
    if lat is None or lon is None:
        return 1.0
    for la0, la1, lo0, lo1, scale in IZMIR_HOTSPOTS:
        if la0 <= lat <= la1 and lo0 <= lon <= lo1:
            return scale
    return 1.0


def _match_izum_artery(edge: dict) -> Optional[dict]:
    """Kenarın cadde adını İZUM'un 39 ana arter kaza/yoğunluk profiliyle eşleştirir."""
    if not _IZUM_ARTERIES:
        return None
    rkey = edge.get("road_key")
    if rkey is None:
        rkey = normalize_road_key(edge.get("name", ""))
    if not rkey:
        return None
    if rkey in _IZUM_ARTERIES:
        return _IZUM_ARTERIES[rkey]
    for k, info in _IZUM_ARTERIES.items():
        if len(k) >= 5 and k in rkey:
            return info
    return None


@dataclass
class DelayMatrix:
    """İBB İZUM + canlı HERE/TomTom + hava durumu hibrit gecikme modeli."""
    traffic: Dict[Tuple[str, int], float] = field(default_factory=_default_traffic)
    delay_prob: Dict[Tuple[str, int], float] = field(default_factory=_default_delay_prob)
    day_type: str = WEEKDAY
    weather: str = "clear"
    live_overlay: Optional[TrafficOverlay] = None
    source_label: str = "İBB İZUM Resmi Açık Veri Kalibrasyonu"

    @classmethod
    def for_query(cls, day_type: str = WEEKDAY, hour: float = 8.0,
                  weather: str = "clear", allow_live: bool = True) -> "DelayMatrix":
        """Sorgu için varsa canlı/snapshot katmanını, yoksa İZUM kalibrasyonunu hazırlar."""
        norm_day = WEEKDAY if day_type == WEEKDAY else WEEKEND
        overlay, label = get_traffic_overlay(norm_day, int(hour), allow_live_fetch=allow_live)
        return cls(day_type=norm_day, weather=weather, live_overlay=overlay, source_label=label)

    def _key(self, time_min: float) -> Tuple[str, int]:
        return (self.day_type, int(time_min // 60) % 24)

    def traffic_multiplier(self, time_min: float, edge: dict) -> float:
        """Ajanın `traffic_fn` imzası (1.0 - 2.5)."""
        w_traffic, _ = WEATHER_FACTORS.get(self.weather, (1.0, 1.0))

        # 1) Canlı / Snapshot sokak hızı varsa doğrudan kullan
        if self.live_overlay is not None:
            hit = self.live_overlay.lookup(edge.get("mid_lat"), edge.get("mid_lon"))
            if hit is not None:
                return clamp_traffic_multiplier(hit[0] * w_traffic)

        # 2) İBB İZUM saatlik eğri + cadde bazlı İZUM kaza/yoğunluk ölçeği + yol sınıfı
        base = self.traffic[self._key(time_min)]
        hw = str(edge.get("highway", ""))
        road_scale = ROAD_CLASS_SCALE.get(hw, 1.0)
        art = _match_izum_artery(edge)
        art_scale = art["traffic_scale"] if (art and base > 1.15) else 1.0
        zone_scale = _hotspot_scale(edge) if base > 1.15 else 1.0
        extra = (base - 1.0) * road_scale * art_scale * zone_scale * edge.get("traffic_scale", 1.0)
        return clamp_traffic_multiplier((1.0 + extra) * w_traffic)

    def heavy_traffic_probability(self, time_min: float, edge: dict, mult: float) -> float:
        """Ağır sıkışıklık / kaza kuyruğu olasılığı p_heavy (0.05 - 0.88)."""
        _, w_delay = WEATHER_FACTORS.get(self.weather, (1.0, 1.0))
        if self.live_overlay is not None:
            hit = self.live_overlay.lookup(edge.get("mid_lat"), edge.get("mid_lon"))
            if hit is not None:
                return min(0.88, max(0.05, hit[1] * w_delay))

        p = (mult - 1.0) / 1.5
        art = _match_izum_artery(edge)
        if art and mult > 1.15:
            p += art["extra_heavy_prob"]
        if self.weather != "clear":
            p *= 1.15
        return min(0.88, max(0.05, p))

    def delay_probability(self, time_min: float, edge: dict) -> float:
        """Toplu taşıma sefer rötar olasılığı."""
        base = self.delay_prob[self._key(time_min)]
        _, w_delay = WEATHER_FACTORS.get(self.weather, (1.0, 1.0))
        scale = edge.get("delay_risk", 0.15) / 0.15
        return min(0.9, base * scale * w_delay)

    def agent_functions(self) -> Tuple[Callable, Callable]:
        """Geriye dönük uyumlu (traffic_fn, delay_fn) çifti."""
        return self.traffic_multiplier, self.delay_probability

    def agent_functions_full(self) -> Tuple[Callable, Callable, Callable]:
        """(traffic_fn, delay_fn, heavy_prob_fn) üçlüsü."""
        return self.traffic_multiplier, self.delay_probability, self.heavy_traffic_probability
