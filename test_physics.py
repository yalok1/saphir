import unittest
import torch
from physics.simulator import step, simulate, initial_fields
from physics.constraints import energy_loss, maximum_principle_loss, variance_loss, pde_loss, energy_projection
from evaluation.metrics import rollout, evaluate, tradeoff


class TestHeat(unittest.TestCase):
    def setUp(self):
        self.u = initial_fields(3, 42, 16)

    def test_constant(self):
        x = torch.ones_like(self.u)
        torch.testing.assert_close(x, step(x))

    def test_boundary(self):
        x = torch.zeros_like(self.u)
        x[...,0,0] = 1
        self.assertAlmostEqual(step(x)[0,0,-1,0].item(), .15)
        self.assertAlmostEqual(step(x)[0,0,0,-1].item(), .15)

    def test_mode(self):
        u = torch.cos(torch.arange(16) * 2 * torch.pi / 16).expand_as(self.u)
        torch.testing.assert_close(step(u), u*(1-.6*torch.sin(torch.tensor(torch.pi/16))**2))

    def test_stability(self):
        with self.assertRaises(ValueError):
            step(self.u, .26)

    def test_losses(self):
        x = (self.u*2).requires_grad_()
        total = sum(f(self.u, x) for f in [energy_loss, maximum_principle_loss, variance_loss, pde_loss])
        total.backward()
        self.assertTrue(torch.isfinite(x.grad).all() and x.grad.abs().sum()>0)
        self.assertLess(float(energy_loss(self.u, energy_projection(self.u, x)).detach()), 1e-12)

    def test_rollout(self):
        x = simulate(self.u)
        p = rollout(lambda a,b: step(b), x[:,:2])
        self.assertEqual(p.shape, (3,50,1,16,16))
        self.assertEqual(float(evaluate(p,x)["rmse_K"].max()), 0)
        self.assertGreater(tradeoff(p+.001, p.roll(3,-1), x)["conflicts"], 0)

if __name__ == "__main__":
    unittest.main()
