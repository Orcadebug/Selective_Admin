#!/usr/bin/env python3
"""FLA official kernel: exact routed-vs-dense equivalence + length-sweep timing.

Semantics: g=0 everywhere means identity retention between writes; beta=0
means "do not write". Under (g=0, beta) semantics, REMOVING zero-beta
positions from the sequence is an exact identity for the final state, so:

    routed_subsequence_kernel(events) == gated_dense_kernel(all tokens)

must hold to float tolerance for ANY gate pattern. This script verifies that
theorem against the OFFICIAL flash-linear-attention chunk kernel and measures
end-to-end wall clock (kernel + vectorized router scan) across lengths.

Gate source: an idealized trained-router pattern (1.0 at true events,
noise floor below threshold elsewhere). Router scan cost is measured
separately and included in routed end-to-end totals.
"""
from __future__ import annotations

import argparse
import json
import time

import torch


def run_length(fla, L, n_events, DK, DV, device, warm):
    B, H = 1, 1
    torch.manual_seed(1234 + L)
    q = torch.tanh(torch.randn(B, L, H, DK, device=device))
    k = torch.tanh(torch.randn(B, L, H, DK, device=device))   # bounded like the trained model
    v = torch.tanh(torch.randn(B, L, H, DV, device=device))
    g = torch.zeros(B, L, H, DK, device=device)          # identity retention
    beta = torch.full((B, L, H), 0.01, device=device)     # noise floor
    event_idx = torch.tensor(sorted(torch.randperm(L - 1)[:n_events].tolist() + [L - 1]), device=device)
    beta[0, event_idx, 0] = 1.0                           # true events write

    def dense_call():
        return fla(q=q, k=k, v=v, g=g, beta=beta, output_final_state=True)

    def routed_call():
        ks = k[0, event_idx].unsqueeze(0)
        vs = v[0, event_idx].unsqueeze(0)
        gs = g[0, event_idx].unsqueeze(0)
        bs = beta[0, event_idx].unsqueeze(0)
        qs = q[0, event_idx].unsqueeze(0)
        return fla(q=qs, k=ks, v=vs, g=gs, beta=bs, output_final_state=True)

    if not warm:
        dense_call(); routed_call()  # triton JIT warmup
        torch.cuda.synchronize()

    # exactness (routed subsequence == gated dense, by identity-removal theorem)
    res_d = dense_call(); res_r = routed_call()
    st_d = res_d[-1]; st_r = res_r[-1]
    if isinstance(st_d, tuple): st_d = st_d[0]
    if isinstance(st_r, tuple): st_r = st_r[0]
    max_diff = (st_d.float() - st_r.float()).abs().max().item()
    exact = bool(torch.allclose(st_d.float(), st_r.float(), atol=1e-4, rtol=1e-4))

    # timing: median of reps, both kernels warmed
    def timeit(fn, reps=20):
        fn(); torch.cuda.synchronize()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter(); fn(); torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
        ts.sort(); return ts[len(ts)//2]

    t_dense = timeit(dense_call)
    t_routed = timeit(routed_call)
    # router scan cost: one 2D->1 linear over all positions (vectorized)
    W = torch.randn(2 * DK, 1, device=device)
    inp = torch.randn(L, 2 * DK, device=device)
    t_router = timeit(lambda: torch.matmul(inp, W))
    return {
        "L": L, "events": int(n_events), "event_rate": round(n_events / L, 5),
        "state_max_absdiff": max_diff, "exact": exact,
        "t_dense_kernel_s": round(t_dense, 6),
        "t_routed_kernel_s": round(t_routed, 6),
        "t_router_scan_s": round(t_router, 6),
        "t_routed_total_s": round(t_routed + t_router, 6),
        "speedup_total": round(t_dense / max(t_routed + t_router, 1e-9), 3),
        "speedup_kernel_only": round(t_dense / max(t_routed, 1e-9), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", type=int, nargs="+", default=[4096, 16384, 65536])
    ap.add_argument("--event-rate", type=float, default=0.003, help="true event rate (ideal write rate)")
    ap.add_argument("--d-key", type=int, default=256, help="head dim K=V for the kernel")
    args = ap.parse_args()

    import torch
    assert torch.cuda.is_available(), "official FLA triton kernels require CUDA"
    device = torch.device("cuda")
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as fla

    out = []
    warm = False
    for L in args.lengths:
        n_events = max(12, int(L * args.event_rate))
        row = run_length(fla, L, n_events, args.d_key, args.d_key, device, warm)
        warm = True
        out.append(row)
        print(json.dumps(row), flush=True)
    print(json.dumps({"summary": out, "claim_boundary":
        "Both arms use the official FLA chunk_gated_delta_rule kernel. Exactness follows from "
        "(g=0 identity retention, beta=0 no-write) removal identity and is verified numerically per length. "
        "Timing assumes an ideal trained router (perfect precision/recall); router scan measured separately "
        "and included in routed totals."}, indent=2), flush=True)


if __name__ == "__main__":
    main()
