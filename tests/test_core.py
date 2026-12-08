"""Birim testleri: python -m unittest discover -s tests -v  (proje kökünden)."""
import os
import sys
import unittest

import networkx as nx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.cost_functions import calculate_car_cost, calculate_edge_cost, calculate_transit_cost
from core.delay_model import DelayMatrix
from core.graph_adapter import corridor_subgraph, nearest_node
from core.mdp_agent import RoutingMDPAgent, TinaztepeMDPState


def mock_graph() -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    g.add_node("A", x=27.00, y=38.00)
    g.add_node("B", x=27.01, y=38.00)
    g.add_node("T", x=27.02, y=38.00)
    g.add_node("S", x=27.015, y=38.01)
    g.add_edge("A", "B", mode="drive", length_km=4, speed_kph=50, signal_wait_min=1.0, free_min=10.8)
    g.add_edge("B", "T", mode="drive", length_km=6, speed_kph=70, signal_wait_min=0.5, free_min=5.6)
    g.add_edge("A", "S", mode="walk", walk_min=5, free_min=5)
    g.add_edge("S", "T", mode="transit", wait_min=6, in_vehicle_min=25, delay_risk=0.2, free_min=31)
    return g


class CostTests(unittest.TestCase):
    def test_car_cost(self):
        self.assertAlmostEqual(calculate_car_cost(3, 50, 1.8, 0.5), 6.98, places=2)

    def test_car_multiplier_clamped(self):
        self.assertAlmostEqual(calculate_car_cost(5, 60, 9.0), calculate_car_cost(5, 60, 2.5))

    def test_transit_cost_with_transfer(self):
        self.assertAlmostEqual(calculate_transit_cost(4, 6, 20, 1.5, True), 38.0)

    def test_edge_cost_dispatch(self):
        self.assertAlmostEqual(calculate_edge_cost({"mode": "walk", "walk_min": 7}), 7.0)
        with self.assertRaises(ValueError):
            calculate_edge_cost({"mode": "uçak"})

    def test_invalid_speed(self):
        with self.assertRaises(ValueError):
            calculate_car_cost(1, 0)


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.agent = RoutingMDPAgent(mock_graph(), "T")

    def test_actions_by_mode(self):
        car = self.agent.get_actions(TinaztepeMDPState("A", 480, "car"))
        bus = self.agent.get_actions(TinaztepeMDPState("A", 480, "transit"))
        self.assertEqual([a.target for a in car], ["B"])
        self.assertEqual([a.target for a in bus], ["S"])

    def test_transition_probabilities_sum_to_one(self):
        s = TinaztepeMDPState("A", 480, "car")
        a = self.agent.get_actions(s)[0]
        total = sum(p for _, p, _ in self.agent.get_transition_states_and_probs(s, a))
        self.assertAlmostEqual(total, 1.0)

    def test_peak_slower_than_offpeak(self):
        vals = {}
        for h in (3, 8):
            s = TinaztepeMDPState("A", h * 60, "car")
            self.agent.values.clear()
            self.agent.value_iteration(s)
            vals[h] = self.agent.compute_value(s)[0]
        self.assertGreater(vals[8], vals[3])

    def test_dead_end_is_infinite(self):
        g = mock_graph()
        g.add_edge("A", "X", mode="drive", length_km=1, speed_kph=50)
        agent = RoutingMDPAgent(g, "T")
        v, _ = agent.compute_value(TinaztepeMDPState("X", 480, "car"))
        self.assertEqual(v, float("inf"))


class AdapterTests(unittest.TestCase):
    def test_nearest_node(self):
        self.assertEqual(nearest_node(mock_graph(), 38.0, 27.019), "T")

    def test_corridor_keeps_path(self):
        sub = corridor_subgraph(mock_graph(), "A", "T")
        self.assertTrue({"A", "B", "T"} <= set(sub.nodes))

    def test_delay_matrix_range(self):
        m = DelayMatrix()
        self.assertTrue(1.0 <= m.traffic_multiplier(480, {}) <= 2.5)
        self.assertLess(m.traffic_multiplier(180, {}), m.traffic_multiplier(480, {}))

    def test_izum_artery_and_live_overlay(self):
        from core.graph_adapter import normalize_road_key
        from core.live_traffic import TrafficOverlay
        m = DelayMatrix(day_type="weekday")
        # Yeşildere Caddesi (3928 İZUM kaza kaydı) ara sokağa göre daha yüksek çarpan ve ağır trafik riski almalı
        yesildere = {"highway": "primary", "name": "Yeşildere Caddesi",
                     "road_key": normalize_road_key("Yeşildere Caddesi")}
        quiet = {"highway": "residential", "name": "1234. Sokak", "road_key": "1234"}
        m_yes = m.traffic_multiplier(8 * 60, yesildere)
        m_qui = m.traffic_multiplier(8 * 60, quiet)
        self.assertGreater(m_yes, m_qui)
        self.assertGreater(
            m.heavy_traffic_probability(8 * 60, yesildere, m_yes),
            m.heavy_traffic_probability(8 * 60, quiet, m_qui),
        )
        # Canlı TrafficOverlay mekansal eşleşme önceliği
        ov = TrafficOverlay([(38.3965, 27.1445, 2.35, 0.78)], provider="TestLive")
        m_live = DelayMatrix(day_type="weekday", live_overlay=ov)
        edge_near = {"mid_lat": 38.3966, "mid_lon": 27.1446, "highway": "residential"}
        self.assertAlmostEqual(m_live.traffic_multiplier(3 * 60, edge_near), 2.35, places=2)
        self.assertAlmostEqual(m_live.heavy_traffic_probability(3 * 60, edge_near, 2.35), 0.78, places=2)

    def test_gates_and_closed_zone(self):
        from core.campus import ACTIVE_GATES, CLOSED_GATES, in_closed_gate_zone, resolve_gates
        from core.graph_adapter import _is_closed_edge
        # Aktif iki kapı ve kapalı Batı Kapısı (OSM + GTFS ile doğrulanmış konumlar)
        self.assertEqual(set(ACTIVE_GATES), {"hukuk", "ust"})
        self.assertEqual(set(CLOSED_GATES), {"bati"})
        self.assertTrue(_is_closed_edge(38.37585, 27.19360))     # Batı Kapısı
        self.assertFalse(_is_closed_edge(38.37262, 27.19635))    # Hukuk kapısı AÇIK
        self.assertFalse(_is_closed_edge(38.36912, 27.21447))    # Üst kapı AÇIK
        self.assertTrue(in_closed_gate_zone(38.376, 27.1938))    # 'Tınaztepe' durağı (hat 412)
        self.assertEqual(resolve_gates("auto"), ["hukuk", "ust"])
        self.assertEqual(resolve_gates("dogu"), ["hukuk"])       # eski takma ad
        with self.assertRaises(ValueError):
            resolve_gates("bati")


class GtfsGateTests(unittest.TestCase):
    """Gerçek ESHOT GTFS verisi varsa: hangi hat hangi kapıya giriyor tutarlı mı?"""

    GTFS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "data", "gtfs_izmir", "eshot", "stop_times.txt")

    @unittest.skipUnless(os.path.exists(GTFS), "GTFS verisi indirilmemiş (scripts/download_gtfs.py)")
    def test_gate_line_attribution(self):
        from core.campus import ACTIVE_GATES
        from core.planner import GTFS_ROOT
        from core.transit_graph import attach_point, build_transit_graph, load_patterns
        g = build_transit_graph(load_patterns(GTFS_ROOT, "weekday"), 8)
        lines = {}
        for key, gate in ACTIVE_GATES.items():
            gg = g.copy()
            goal = attach_point(gg, gate.lat, gate.lon, goal=True, k=12,
                                radius_m=gate.attach_radius_m, strict=True)
            into = set()
            for u, _, d in gg.in_edges(goal, data=True):
                if gg.nodes[u].get("kind") == "onboard":
                    into.add(str(gg.nodes[u].get("line")))
            stops = {gg.nodes[u].get("name") for u, _ in gg.in_edges(goal)}
            lines[key] = (into, stops)
        ust_lines = " ".join(lines["ust"][0])
        for ln in ("290", "390", "690"):
            self.assertIn(ln, ust_lines)
        self.assertNotIn("171", ust_lines)                       # 171 üstten girmez
        self.assertTrue(lines["ust"][1] <= {"Kampüs Çıkış"})     # üst kapıya sadece 'Kampüs Çıkış'
        hukuk_lines = " ".join(lines["hukuk"][0])
        self.assertIn("171", hukuk_lines)
        for ln in ("290", "390", "690", "412"):                  # 90'lılar üstten, 412 Batı (kapalı)
            self.assertNotIn(ln, hukuk_lines.split())


if __name__ == "__main__":
    unittest.main()
