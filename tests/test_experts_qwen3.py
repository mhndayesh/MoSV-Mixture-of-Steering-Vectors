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


if __name__ == "__main__":
    unittest.main()
