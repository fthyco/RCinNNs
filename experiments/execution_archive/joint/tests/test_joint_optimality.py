import math
import unittest
import torch
import joint_optimality as j
from structural_reference import RefModel
from adaptive_capacity import initialize

class JointObjectiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        j.fused_cpu.install("fused")
        RefModel.formulation = "latent"

    def setUp(self):
        self.m = RefModel(42,2,96)
        self.m.mode = "scheduled"
        self.m.allocation_cap = 96
        self.m.ablation = "no_rb"
        initialize(self.m,"scheduled")
        self.opt = self.m.enforce(self.m.optimizer())
        self.x = torch.randn(32,2,generator=torch.Generator().manual_seed(17),dtype=torch.float64)
        self.y = (self.x[:,0]>0).double()

    def test_objective_value_and_gradients(self):
        obj,fit,kl = j.objective(self.m,self.x,self.y,2048,42)
        torch.testing.assert_close(obj,2048*fit+kl,atol=1e-9,rtol=1e-12)
        obj.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in self.m.parameters()))
        self.assertEqual(j.UnitScale().multiplier,1.0)

    def test_target_free_step_and_risk(self):
        f,k = j.step(self.m,self.opt,self.x,self.y,2048,43,None)
        self.assertTrue(math.isfinite(f) and math.isfinite(k))
        self.opt = self.m.enforce(self.opt)
        self.assertLessEqual(self.m.risk(),.01+1e-12)
        for t in (20,400,500):
            self.opt = self.m.resize(self.opt,j.reserve_target(self.m,t))
            self.assertLessEqual(self.m.risk(),.01+1e-12)

    def test_common_objective_at_unit_scale(self):
        # At initial multiplier 1 the matched control has the identical objective.
        a,_,_ = j.objective(self.m,self.x,self.y,2048,44)
        b,_,_ = j.objective(self.m,self.x,self.y,2048,44,j.DualConstraint(target=.15).multiplier)
        torch.testing.assert_close(a,b,atol=0,rtol=0)

if __name__ == "__main__":
    unittest.main()
