"""Fast regression checks for the public risk-repair primitive (stdlib only)."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from risk_repair import joint_risk, repair


class RiskRepairTests(unittest.TestCase):
    def setUp(self):
        self.cuts = [math.log(math.expm1(math.log(10) / w)) for w in range(1, 97)]
        self.mu = [-3.0086137070510097, -.5268808284755515, -.5268808284755515]
        self.sigma = [.3] * 3

    def test_exact_independent_product(self):
        self.assertAlmostEqual(joint_risk([0, 0], [1, 1], [0], [1, 1]), .75)

    def test_monotone_allocation(self):
        self.assertLess(joint_risk(self.mu, self.sigma, self.cuts, (96, 20, 20)),
                        joint_risk(self.mu, self.sigma, self.cuts, (96, 10, 10)))

    def test_repair_preserves_lower_bound(self):
        initial = (96, 10, 10)
        result = repair(self.mu, self.sigma, self.cuts, initial)
        self.assertEqual(result.status, "repaired")
        self.assertTrue(all(a >= b for a, b in zip(result.widths, initial)))
        self.assertLessEqual(result.risk, .01 + 1e-12)
        self.assertEqual(result.increments, sum(result.widths) - sum(initial))

    def test_unchanged_when_feasible(self):
        result = repair(self.mu, self.sigma, self.cuts, (96, 96, 96))
        self.assertEqual(result.status, "unchanged")
        self.assertEqual(result.increments, 0)

    def test_infeasible_cap(self):
        self.assertEqual(repair([-20.] * 3, self.sigma, self.cuts, (96,) * 3).status,
                         "infeasible")

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            repair(self.mu, [0, 1, 1], self.cuts, (1, 1, 1))


if __name__ == "__main__":
    unittest.main()
