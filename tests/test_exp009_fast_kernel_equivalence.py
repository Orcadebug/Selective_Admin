"""Equivalence test: batched fast kernel vs reference sequential loop."""
import unittest

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover - local lightweight env may lack torch
    torch = None


def reference_forward(self, x, tok, thr=None):
    """Verbatim pre-optimization loop (kept here as the equivalence oracle)."""
    import torch
    from experiments.exp_009_ruler_mutable_kv.train_eval import masks
    B, L, _ = x.shape; c = self.cfg
    u = self.norm(x); is_key, is_value, is_query = masks(tok, c)
    mem = torch.zeros(B, c.d_key, c.d_value); pending = torch.zeros(B, c.d_key)
    ys = []; gates = []
    for t in range(L):
        ut = u[:, t]
        k = torch.tanh(self.k(ut)); q = torch.tanh(self.q(ut)); v = torch.tanh(self.v(ut))
        alpha = torch.sigmoid(self.alpha(ut)).unsqueeze(-1) if c.alpha_mode == 'learned' else torch.ones(B, c.d_key, 1)
        beta = torch.sigmoid(self.beta(ut)); beta_mean = beta.mean(-1)
        if self.routed:
            prev = torch.zeros_like(ut) if t == 0 else u[:, t - 1]
            r = torch.sigmoid(self.router(torch.cat([prev, ut], -1)).squeeze(-1))
            g = beta_mean if c.route_combine == 'beta_only' else (r if c.route_combine == 'router_only' else r * beta_mean)
        else:
            g = (~is_query[:, t]).to(x.dtype)
        if thr is not None:
            g = (g >= thr).to(x.dtype)
        readq = torch.bmm(q.unsqueeze(1), mem).squeeze(1); ys.append(self.read_out(readq))
        uk = torch.where(is_value[:, t, None], pending, k); khat = uk * torch.sqrt(beta.clamp_min(1e-6))
        read = torch.bmm(khat.unsqueeze(1), mem).squeeze(1); delta = v - read
        mem = alpha * mem + g[:, None, None] * torch.bmm(khat.unsqueeze(2), delta.unsqueeze(1)) / float(c.d_key)
        pending = torch.where(is_key[:, t, None], k, pending); gates.append(g)
    y = torch.stack(ys, 1); x = x + y; x = x + self.ffn(self.ffn_norm(x))
    return x, torch.stack(gates, 1)


@unittest.skipIf(torch is None, "torch not installed")
class FastKernelEquivalenceTests(unittest.TestCase):
    def _make(self, combine, seed):
        import torch
        from experiments.exp_009_ruler_mutable_kv.train_eval import Config, Gen, LM
        torch.manual_seed(seed)
        cfg = Config(num_keys=8, num_queries=4, num_distractors=111, filler_vocab=512,
                     value_vocab=64, decoy_count=8, overwrite_count=4,
                     query_after_overwrites=True, hard_decoy_templates=True,
                     d_model=64, d_key=32, d_value=32, router_hidden=32, ffn_mult=4,
                     alpha_mode='learned', route_combine=combine)
        batch = Gen(cfg, seed + 4, 0.5).sample_batch(2, torch.device('cpu'))
        m = LM(cfg, 'dense' if combine == '__dense' else 'calibrated_sparse'); m.eval()
        ref = LM(cfg, 'dense' if combine == '__dense' else 'calibrated_sparse')
        ref.load_state_dict(m.state_dict()); ref.eval()
        return cfg, batch, m, ref

    def test_batched_kernel_matches_reference_loop(self):
        import torch
        for combine in ('router_only', 'router_beta', 'beta_only'):
            with self.subTest(combine=combine):
                cfg, batch, m, ref = self._make(combine, 7)
                with torch.no_grad():
                    out_new = m(batch['token_ids'])
                    xb, gr = reference_forward(ref.block, ref.emb(batch['token_ids']), batch['token_ids'])
                from experiments.exp_009_ruler_mutable_kv.train_eval import masks
                qmask = masks(batch['token_ids'], cfg)[2]
                xr = ref.head(xb[qmask].view(batch['token_ids'].shape[0], cfg.total_queries, -1))
                self.assertLess((out_new['all_query_logits'] - xr).abs().max().item(), 1e-4)
                self.assertLess((out_new['write_gate'] - gr).abs().max().item(), 1e-5)

    def test_thresholded_route_matches_reference(self):
        import torch
        from experiments.exp_009_ruler_mutable_kv.train_eval import Config, Gen, LM, masks
        torch.manual_seed(3)
        cfg = Config(num_keys=8, num_queries=4, num_distractors=111, filler_vocab=512,
                     value_vocab=64, decoy_count=8, overwrite_count=4,
                     query_after_overwrites=True, hard_decoy_templates=True,
                     d_model=64, d_key=32, d_value=32, router_hidden=32, ffn_mult=4,
                     alpha_mode='learned', route_combine='router_only')
        batch = Gen(cfg, 5, 0.5).sample_batch(2, torch.device('cpu'))
        m = LM(cfg, 'calibrated_sparse'); m.eval()
        ref = LM(cfg, 'calibrated_sparse'); ref.load_state_dict(m.state_dict()); ref.eval()
        with torch.no_grad():
            out_new = m(batch['token_ids'], 0.1)
            xb, gr = reference_forward(ref.block, ref.emb(batch['token_ids']), batch['token_ids'], 0.1)
            qmask = masks(batch['token_ids'], cfg)[2]
            xr = ref.head(xb[qmask].view(batch['token_ids'].shape[0], cfg.total_queries, -1))
        self.assertLess((out_new['all_query_logits'] - xr).abs().max().item(), 1e-4)
        self.assertLess((out_new['write_gate'] - gr).abs().max().item(), 1e-5)


if __name__ == '__main__':
    unittest.main()
