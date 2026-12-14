"""Light tests for the Qwen3 experts (mosv/experts_qwen3.py): the layout matches the GGUF export and starts as a no-op. CPU only.

Run: python -m pytest tests/test_experts_qwen3.py   (skips when torch is missing)
"""

import importlib.util
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "needs torch")
class TestSteer(unittest.TestCase):
    def make(self):
        import torch

        from mosv.experts_qwen3 import LAYERS, Steer

        steer = Steer(["none", "engineering"], width=8, device="cpu", ff=4)
        mlps = {l: torch.nn.Linear(8, 8, bias=False).half() for l in LAYERS}
        model = type("M", (), {})()
        model.model = type("C", (), {})()
        model.model.layers = {l: type("L", (), {"mlp": mlps[l]})() for l in LAYERS}
        steer.attach(model)
        return steer, mlps

    def test_to_moe_matches_export_layout_and_expert_zero_is_none(self):
        steer, _ = self.make()
        part = steer.to_moe()["layers"][9]
        self.assertEqual(part["gate_inp"].shape, (2, 8))
        self.assertEqual(part["gate_exps"].shape, (2, 4, 8))
        self.assertEqual(part["down_exps"].shape, (2, 8, 4))
        self.assertEqual(str(part["up_exps"].dtype), "float16")
        self.assertEqual(float(abs(part["gate_exps"][0]).sum()), 0.0)

    def test_fresh_steer_changes_nothing_then_routes_and_adds(self):
        import torch

        steer, mlps = self.make()
        mlp = mlps[9]
        torch.manual_seed(0)
        x = torch.randn(1, 5, 8).half()
        base = mlp(x)  # hooked, but down = 0 and the all-zero gate picks expert 0
        self.assertTrue(torch.equal(base, torch.nn.functional.linear(x, mlp.weight)))
        with torch.no_grad():
            steer.gate[9][1] = 1.0  # tokens whose features sum above zero now pick the topic expert
            steer.experts[9]["down"].fill_(0.5)
            steer.experts[9]["gate"].fill_(0.5)
            steer.experts[9]["up"].fill_(0.5)
        out = mlp(x)
        picked = (x.float().sum(-1) > 0)[0]
        changed = (out != base).any(-1)[0]
        self.assertTrue(torch.equal(picked, changed))
        self.assertAlmostEqual(sum(steer.routed_share()[9].values()), 1.0, places=3)

    def test_expert_norms_are_bounded_and_hook_matches_gguf_export(self):
        import torch

        steer, mlps = self.make()
        mlp = mlps[9]
        steer.gate[9][1] = 1.0
        opt = torch.optim.AdamW(steer.parameters(), lr=0.5)
        x = torch.ones(1, 3, 8).half()
        for _ in range(25):
            opt.zero_grad()
            (-mlp(x).float().sum()).backward()  # maximize expert output aggressively
            opt.step()
            steer.clamp_norms_()

        moe_l9 = steer.to_moe()["layers"][9]
        g_exp = torch.from_numpy(moe_l9["gate_exps"][1]).float()
        u_exp = torch.from_numpy(moe_l9["up_exps"][1]).float()
        d_exp = torch.from_numpy(moe_l9["down_exps"][1]).float()

        self.assertLessEqual(float(g_exp.norm()), steer.gate_cap + 1e-2)
        self.assertLessEqual(float(u_exp.norm()), steer.gate_cap + 1e-2)
        self.assertLessEqual(float(d_exp.norm()), steer.down_cap + 1e-2)

        hook_extra = (mlp(x) - torch.nn.functional.linear(x, mlp.weight)).float()
        gguf_extra = (torch.nn.functional.silu(x.float() @ g_exp.T) * (x.float() @ u_exp.T)) @ d_exp.T
        self.assertTrue(torch.allclose(hook_extra, gguf_extra, atol=2e-2, rtol=2e-2))

    def test_project_envelope_and_rebalance_preserve_output_and_balance_norms(self):
        import torch
        from mosv.experts_qwen3 import Steer

        steer = Steer(["none", "story"], width=16, device="cpu", ff=8, layers=(9,), seed=1, force_expert=1, max_mlp_ratio=0.08)
        with torch.no_grad():
            steer.experts[9]["up"].mul_(50.0)
            steer.experts[9]["down"].normal_(0, 1e-4)
        x = torch.randn(8, 16)
        g = steer.experts[9]["gate"][0].detach()
        u0 = steer.experts[9]["up"][0].detach().clone()
        d0 = steer.experts[9]["down"][0].detach().clone()
        y_before = (torch.nn.functional.silu(x @ g.T) * (x @ u0.T)) @ d0.T

        steer.rebalance_()
        u1 = steer.experts[9]["up"][0].detach()
        d1 = steer.experts[9]["down"][0].detach()
        y_after = (torch.nn.functional.silu(x @ g.T) * (x @ u1.T)) @ d1.T
        self.assertAlmostEqual(float(u1.norm()), float(d1.norm()), places=5)
        self.assertTrue(torch.allclose(y_before, y_after, atol=1e-6, rtol=1e-5))

        # project_envelope_ must scale both up and down equally by sqrt(limit / r)
        steer._last_ratios[9] = 0.32
        u_pre, d_pre = float(u1.norm()), float(d1.norm())
        steer.project_envelope_(max_ratio=0.08)
        self.assertAlmostEqual(float(steer.experts[9]["up"][0].norm()) / u_pre, 0.5, places=5)
        self.assertAlmostEqual(float(steer.experts[9]["down"][0].norm()) / d_pre, 0.5, places=5)


if __name__ == "__main__":
    unittest.main()
