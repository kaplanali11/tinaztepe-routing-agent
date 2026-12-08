"""Gün, saat, yol tipi, İzmir darboğaz bölgeleri ve hava durumu tabanlı olasılıksal gecikme modeli.

RoutingMDPAgent'a `traffic_fn` ve `delay_fn` olarak bağlanır.
Gerçek trafik sensör verisi gelene kadar İzmir'in bilinen yoğunluk örüntülerini
(sabah/akşam iş-okul saatleri, ana arterler, Gaziemir/Şirinyer/Yeşildere/Altınyol
darboğazları ve yağmur etkisi) temsil eder.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Tuple

try:
    from core.cost_functions import clamp_traffic_multiplier
except ImportError:  # pragma: no cover
    from cost_functions import clamp_traffic_multiplier

WEEKDAY, WEEKEND = "weekday", "weekend"

# Hava durumu etkileri: (trafik çarpanı, toplu taşıma rötar çarpanı)
WEATHER_FACTORS: Dict[str, Tuple[float, float]] = {
    "clear": (1.00, 1.00),
    "rain": (1.25, 1.40),
    "storm": (1.40, 1.70),
}

# Yol sınıfına göre yoğun saat sıkışıklık duyarlılığı
# Ana arterler yoğun saatte ara sokaklara göre daha çok kilitlenir -> MDP alternatif arayabilir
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

# İzmir darboğaz bölgeleri: (lat_min, lat_max, lon_min, lon_max, çarpan)
# DİKKAT: Çarpanlar ölçülmüş/canlı trafik verisi DEĞİL, bilinen yoğunluk örüntülerine dayalı
# VARSAYIMLARDIR. Gerçek trafik verisi (örn. İBB trafik yoğunluk) bağlanınca kalibre edilmelidir.
IZMIR_HOTSPOTS = (
    (38.31, 38.36, 27.12, 27.17, 1.25),      # Gaziemir - Akçay Cd. / Sarnıç / Buca bağlantısı
    (38.380, 38.396, 27.145, 27.175, 1.30),  # Şirinyer - Dokuz Çeşmeler - Hasanağa (Buca Metro şantiyesi)
    (38.368, 38.376, 27.185, 27.200, 1.28),  # Doğuş Cd. / Hukuk kapısı çevresi (Batı Kapısı kapalı, trafik buraya kayar)
    (38.366, 38.371, 27.200, 27.216, 1.22),  # Üst kapı (Kampüs Çıkış) çevresi, ders saatleri yoğunluğu
    (38.40, 38.43, 27.12, 27.16, 1.20),      # Konak - Yeşildere / Varyant
    (38.44, 38.48, 27.13, 27.20, 1.20),      # Altınyol - Bayraklı / Bornova bağlantısı
)


def _default_traffic() -> Dict[Tuple[str, int], float]:
    """(gün tipi, saat) -> baz trafik katsayısı (1.0 - 2.5)."""
    table: Dict[Tuple[str, int], float] = {}
    for h in range(24):
        if h == 8:
            wd = 2.3
        elif h in (7, 9):
            wd = 2.0
        elif h == 18:
            wd = 2.4
        elif h in (17, 19):
            wd = 2.1
        elif h in (10, 12, 13, 16, 20):
            wd = 1.45
        elif h in (6, 11, 14, 15, 21):
            wd = 1.25
        else:
            wd = 1.0
        table[(WEEKDAY, h)] = wd
        # Hafta sonu sabah sakin, öğleden sonra orta yoğunluk
        if 12 <= h <= 18:
            we = 1.45
        elif h in (11, 19, 20):
            we = 1.25
        else:
            we = 1.0
        table[(WEEKEND, h)] = we
    return table


def _default_delay_prob() -> Dict[Tuple[str, int], float]:
    """(gün tipi, saat) -> baz sefer rötar olasılığı."""
    return {k: round(0.08 + (m - 1.0) * 0.18, 3) for k, m in _default_traffic().items()}


def _hotspot_scale(edge: dict) -> float:
    lat = edge.get("mid_lat")
    lon = edge.get("mid_lon")
    if lat is None or lon is None:
        return 1.0
    for la0, la1, lo0, lo1, scale in IZMIR_HOTSPOTS:
        if la0 <= lat <= la1 and lo0 <= lon <= lo1:
            return scale
    return 1.0


@dataclass
class DelayMatrix:
    """Gün, saat, yol sınıfı, İzmir darboğazları ve hava durumuna duyarlı gecikme modeli."""
    traffic: Dict[Tuple[str, int], float] = field(default_factory=_default_traffic)
    delay_prob: Dict[Tuple[str, int], float] = field(default_factory=_default_delay_prob)
    day_type: str = WEEKDAY
    weather: str = "clear"  # "clear" | "rain" | "storm"

    def _key(self, time_min: float) -> Tuple[str, int]:
        return (self.day_type, int(time_min // 60) % 24)

    def traffic_multiplier(self, time_min: float, edge: dict) -> float:
        """Ajanın `traffic_fn` imzası. Yoğunluk fazlalığını yol tipi ve darboğaza göre ölçekler."""
        base = self.traffic[self._key(time_min)]
        w_traffic, _ = WEATHER_FACTORS.get(self.weather, (1.0, 1.0))
        hw = str(edge.get("highway", ""))
        road_scale = ROAD_CLASS_SCALE.get(hw, 1.0)
        zone_scale = _hotspot_scale(edge) if base > 1.2 else 1.0
        extra = (base - 1.0) * road_scale * zone_scale * edge.get("traffic_scale", 1.0)
        m = (1.0 + extra) * w_traffic
        return clamp_traffic_multiplier(m)

    def delay_probability(self, time_min: float, edge: dict) -> float:
        """Ajanın `delay_fn` imzası. Hava durumu ve kenar riskiyle ölçeklenir."""
        base = self.delay_prob[self._key(time_min)]
        _, w_delay = WEATHER_FACTORS.get(self.weather, (1.0, 1.0))
        scale = edge.get("delay_risk", 0.15) / 0.15
        return min(0.9, base * scale * w_delay)

    def agent_functions(self) -> Tuple[Callable, Callable]:
        """RoutingMDPAgent(traffic_fn=..., delay_fn=...) için fonksiyon çifti."""
        return self.traffic_multiplier, self.delay_probability


if __name__ == "__main__":
    import networkx as nx
    from core.mdp_agent import RoutingMDPAgent, TinaztepeMDPState

    g = nx.MultiDiGraph()
    g.add_edge("A", "B", mode="drive", length_km=4, speed_kph=50, signal_wait_min=1.0, highway="primary")
    g.add_edge("B", "T", mode="drive", length_km=6, speed_kph=70, signal_wait_min=0.5, highway="motorway")
    g.add_edge("A", "S1", mode="walk", walk_min=5)
    g.add_edge("S1", "T", mode="transit", wait_min=6, in_vehicle_min=25, delay_risk=0.2)

    for day, weather in ((WEEKDAY, "clear"), (WEEKDAY, "rain"), (WEEKEND, "clear")):
        t_fn, d_fn = DelayMatrix(day_type=day, weather=weather).agent_functions()
        agent = RoutingMDPAgent(g, "T", traffic_fn=t_fn, delay_fn=d_fn)
        for hour in (3, 8, 13, 18):
            row = []
            for mode in ("car", "transit"):
                s = TinaztepeMDPState("A", hour * 60, mode)
                agent.values.clear()
                agent.value_iteration(s)
                row.append(f"{mode}={agent.compute_value(s)[0]:5.1f} dk")
            print(f"{day:8s} {weather:5s} {hour:02d}:00  " + "  ".join(row))
