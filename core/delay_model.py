"""Gün/saat bazlı olasılıksal gecikme modeli (Hafta 8, K2 tarafı).

K1'in hazırlayacağı gecikme matrisini RoutingMDPAgent'a bağlayan köprüdür.
Matris: (gün tipi, saat) -> trafik katsayısı ve sefer rötar olasılığı.
K1 gerçek veriyi verene kadar yer tutucu (sentetik) değerler kullanılır; matris
`DelayMatrix(traffic=..., delay_prob=...)` ile gerçek değerlerle değiştirilebilir.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Tuple

try:
    from core.cost_functions import clamp_traffic_multiplier
except ImportError:  # pragma: no cover
    from cost_functions import clamp_traffic_multiplier

WEEKDAY, WEEKEND = "weekday", "weekend"


def _default_traffic() -> Dict[Tuple[str, int], float]:
    """Sentetik trafik katsayıları: (gün tipi, saat) -> 1.0-2.5."""
    table: Dict[Tuple[str, int], float] = {}
    for h in range(24):
        wd = 1.0
        if h in (7, 8, 9):
            wd = 2.2 if h == 8 else 1.9
        elif h in (17, 18, 19):
            wd = 2.4 if h == 18 else 2.0
        elif h in (6, 10, 16):
            wd = 1.4
        table[(WEEKDAY, h)] = wd
        table[(WEEKEND, h)] = 1.0 + (wd - 1.0) * 0.3
    return table


def _default_delay_prob() -> Dict[Tuple[str, int], float]:
    """Sentetik sefer rötar olasılıkları, trafik yoğunluğuyla orantılı."""
    return {k: round(0.08 + (m - 1.0) * 0.15, 3) for k, m in _default_traffic().items()}


@dataclass
class DelayMatrix:
    """(gün tipi, saat) bazlı trafik katsayısı ve rötar olasılığı tablosu."""
    traffic: Dict[Tuple[str, int], float] = field(default_factory=_default_traffic)
    delay_prob: Dict[Tuple[str, int], float] = field(default_factory=_default_delay_prob)
    day_type: str = WEEKDAY

    def _key(self, time_min: float) -> Tuple[str, int]:
        return (self.day_type, int(time_min // 60) % 24)

    def traffic_multiplier(self, time_min: float, edge: dict) -> float:
        """Ajanın `traffic_fn` imzası. Kenarda 'traffic_scale' varsa ölçeklenir."""
        m = self.traffic[self._key(time_min)] * edge.get("traffic_scale", 1.0)
        return clamp_traffic_multiplier(m)

    def delay_probability(self, time_min: float, edge: dict) -> float:
        """Ajanın `delay_fn` imzası. Kenardaki 'delay_risk' ile ölçeklenir."""
        base = self.delay_prob[self._key(time_min)]
        scale = edge.get("delay_risk", 0.15) / 0.15
        return min(0.9, base * scale)

    def agent_functions(self) -> Tuple[Callable, Callable]:
        """RoutingMDPAgent(traffic_fn=..., delay_fn=...) için fonksiyon çifti."""
        return self.traffic_multiplier, self.delay_probability


if __name__ == "__main__":
    import networkx as nx
    from core.mdp_agent import RoutingMDPAgent, TinaztepeMDPState

    g = nx.MultiDiGraph()
    g.add_edge("A", "B", mode="drive", length_km=4, speed_kph=50, signal_wait_min=1.0)
    g.add_edge("B", "T", mode="drive", length_km=6, speed_kph=70, signal_wait_min=0.5)
    g.add_edge("A", "S1", mode="walk", walk_min=5)
    g.add_edge("S1", "T", mode="transit", wait_min=6, in_vehicle_min=25, delay_risk=0.2)

    for day in (WEEKDAY, WEEKEND):
        t_fn, d_fn = DelayMatrix(day_type=day).agent_functions()
        agent = RoutingMDPAgent(g, "T", traffic_fn=t_fn, delay_fn=d_fn)
        for hour in (3, 8, 13, 18):
            row = []
            for mode in ("car", "transit"):
                s = TinaztepeMDPState("A", hour * 60, mode)
                agent.values.clear()
                agent.value_iteration(s)
                row.append(f"{mode}={agent.compute_value(s)[0]:5.1f} dk")
            print(f"{day:8s} {hour:02d}:00  " + "  ".join(row))

