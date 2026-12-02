#!/usr/bin/env python3
"""Admission-Gated GDN on official FLA kernels.
Key-value recall at 4k/8k/16k. Dense vs Routed comparison."""
import sys, os, time, json, math
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = "cuda"
D = 128; NL = 2; NH = 4; DK = 64; DV = 64
VOCAB = 8277; KEY_OFF = 8205; VAL_OFF = 8213
IS_ID = 8196; MIGHT_ID = 8197

def gen_kv_batch(bs, seq_len, device="cuda"):
    """Generate key-value recall batch with true events + decoys."""
    tokens = torch.randint(8325, 16384, (bs, seq_len), device=device)
    targets = torch.zeros(bs, 4, dtype=torch.long, device=device)
    zone = int(seq_len * 0.7)

    kv_all = {}
    for b in range(bs):
        kvs = {}
        # true facts: 8 keys with IS operator
        for k in range(8):
            v = torch.randint(0, 64, (1,)).item()
            pos = torch.randint(10, max(zone-20, 15), (1,)).item()
            tokens[b, pos] = KEY_OFF + k
            tokens[b, pos+1] = IS_ID
            tokens[b, pos+2] = VAL_OFF + v
            kvs[k] = v
        # overwrites: change some values later
        for _ in range(4):
            k = torch.randint(0, 8, (1,)).item()
            nv = torch.randint(0, 64, (1,)).item()
            if nv == kvs[k]: nv = (nv+13) % 64
            p = torch.randint(zone//2, zone-20, (1,)).item()
            if p > 10:
                tokens[b, p] = KEY_OFF + k
                tokens[b, p+1] = IS_ID
                tokens[b, p+2] = VAL_OFF + nv
                kvs[k] = nv
        # decoys: MIGHT operator
        for _ in range(24):
            k = torch.randint(0, 8, (1,)).item()
            vd = torch.randint(0, 64, (1,)).item()
            if vd == kvs[k]: vd = (vd+17) % 64
            p = torch.randint(10, seq_len-30, (1,)).item()
            tokens[b, p] = KEY_OFF + k
            tokens[b, p+1] = MIGHT_ID
            tokens[b, p+2] = VAL_OFF + vd
        kv_all[b] = kvs

    # queries: ask about 4 random keys per stream
    for b_i in range(bs):
        qk = torch.randperm(8)[:4].tolist()
        for qi, k in enumerate(qk):
            targets[b_i, qi] = kv_all[b_i][k]

    return tokens, targets

class GDNLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.W_q = nn.Linear(D, NH*DK, bias=False)
        self.W_k = nn.Linear(D, NH*DK, bias=False)
        self.W_v = nn.Linear(D, NH*DV, bias=False)
        self.W_o = nn.Linear(NH*DV, D, bias=False)
        self.gate_proj = nn.Linear(D, NH)
        self.norm = nn.LayerNorm(D)
        self.ffn = nn.Sequential(nn.Linear(D, 4*D), nn.GELU(), nn.Linear(4*D, D))
        self.ffn_norm = nn.LayerNorm(D)
        self.admission_gate = nn.Linear(D, NH)
        self.log_decay = nn.Parameter(torch.zeros(NH))

    def forward(self, x, use_admission=True):
        B, T, _ = x.shape; H = NH
        q = self.W_q(x).view(B,T,H,DK)
        k = self.W_k(x).view(B,T,H,DK)
        v = self.W_v(x).view(B,T,H,DV)

        adm = torch.sigmoid(self.admission_gate(x)) if use_admission else torch.ones(B,T,H,device=x.device)
        beta = adm  # admission modulates write strength directly

        g_log = F.logsigmoid(self.log_decay)[None,None,:].expand(B,T,H).contiguous()
        scale = DK ** -0.5

        res = chunk_gated_delta_rule(q=q,k=k,v=v,g=g_log,beta=beta,scale=scale,output_final_state=True)
        o = res[0].reshape(B,T,H*DV)
        x = self.norm(x + self.W_o(o))
        x = x + self.ffn(self.ffn_norm(x))
        return x

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, D)
        self.layers = nn.ModuleList([GDNLayer() for _ in range(NL)])
        self.head = nn.Linear(D, VOCAB)
    def forward(self, tokens, use_admission=True):
        x = self.emb(tokens)
        for layer in self.layers:
            x = layer(x, use_admission)
        return self.head(x)

if __name__ == "__main__":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    model = Model().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params/1e6:.1f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    BS = 2; SEQ_LEN = 4096

    t0 = time.time()

    # PHASE 1: dense training (all positions write)
    print("=== PHASE 1: DENSE ===", flush=True)
    for step in range(800):
        tok, tgt = gen_kv_batch(BS, SEQ_LEN, DEVICE)
        logits = model(tok, use_admission=False)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if (step+1)%50==0: torch.cuda.empty_cache()
        if (step+1)%200==0:
            print(f"  dense {step+1}/800 ce={float(loss):.3f} t={time.time()-t0:.0f}s", flush=True)

    # eval dense
    ok=0;n=0
    with torch.no_grad():
        for _ in range(8):
            tok, tgt = gen_kv_batch(1, SEQ_LEN, DEVICE)
            logits = model(tok, use_admission=False)
            pr = logits[:, -tgt.shape[1]:, :].argmax(-1)
            ok += int((pr==tgt).sum()); n += tgt.numel()
    print(f"  dense acc: {ok}/{n} = {ok/max(1,n):.3f}", flush=True)

    torch.cuda.empty_cache()
    # PHASE 2: routed training (admission gate ON)
    print("=== PHASE 2: ROUTED ===", flush=True)
    for step in range(800):
        tok, tgt = gen_kv_batch(BS, SEQ_LEN, DEVICE)
        logits = model(tok, use_admission=True)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if (step+1)%50==0: torch.cuda.empty_cache()
        if (step+1)%200==0:
            adm_rates = [float(torch.sigmoid(l.admission_gate(torch.ones(1,100,D,device=DEVICE))).mean()) for l in model.layers]
            print(f"  routed {step+1}/800 ce={float(loss):.3f} adm={[round(a,3) for a in adm_rates]} t={time.time()-t0:.0f}s", flush=True)

    # eval routed
    ok=0;n=0
    with torch.no_grad():
        for _ in range(8):
            tok, tgt = gen_kv_batch(1, SEQ_LEN, DEVICE)
            logits = model(tok, use_admission=True)
            pr = logits[:, -tgt.shape[1]:, :].argmax(-1)
            ok += int((pr==tgt).sum()); n += tgt.numel()
    print(f"  routed acc: {ok}/{n} = {ok/max(1,n):.3f}", flush=True)

    print(f"total time: {time.time()-t0:.0f}s")
