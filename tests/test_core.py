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

    def test_bati_gate_closed_and_active_gates(self):
        from core.graph_adapter import _is_closed_edge
        from core.planner import TINAZTEPE_GATES
        self.assertTrue(_is_closed_edge(38.3724, 27.1986))
        self.assertFalse(_is_closed_edge(38.3676, 27.2017))
        self.assertEqual(set(TINAZTEPE_GATES.keys()), {"dogu", "ust"})


if __name__ == "__main__":
    unittest.main()
