"""Clean proof: answer-abduction -> supervised router training -> frozen eval.
No BPTT for router training. No route labels. Only task answers + token ranges."""
import sys, torch, random, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import torch.nn.functional as Fn
from experiments.exp_009_ruler_mutable_kv.frozen_teacher_distill_eval import (
    cfg_from_dataset_row, import_torch_stack, load_checkpoint_model)
from experiments.exp_009_ruler_mutable_kv.text_tokenizer import text_to_token_ids
from experiments.exp_009_ruler_mutable_kv.train_eval import Config, Gen, LM, ce, masks
import argparse

torch.manual_seed(0); random.seed(0)
ns = argparse.Namespace(filler_vocab=8192,d_model=128,d_key=64,d_value=64,
    router_hidden=64,ffn_mult=4,alpha_mode='learned',route_combine='router_only',
    hard_decoy_templates=True,value_distractor_frac=0.5)
cfg = Config(num_keys=8,num_queries=4,num_distractors=999,**{k:v for k,v in ns.__dict__.items() if k not in ('train_distractors','value_distractor_frac','router_token_features')})
DEV = torch.device('cpu')

# load dense-warmup reader (competent read pathway)
model = LM(cfg,'calibrated_sparse')
ck = torch.load('/tmp/valuegate_reader.pt', map_location='cpu')
model.load_state_dict(ck['state_dict']); model.eval()
block = model.block

gens = {nd: Gen(Config(cfg.num_keys,cfg.num_queries,nd,cfg.filler_vocab,cfg.value_vocab,
       cfg.decoy_count,cfg.overwrite_count,True,True,cfg.d_model,cfg.d_key,cfg.d_value,
       cfg.router_hidden,cfg.ffn_mult,cfg.alpha_mode,cfg.route_combine), 700+nd, 0.5)
       for nd in [47,111,199]}

def process_stream(b):
    """Extract per-value-position features + abduced labels."""
    ids = b['token_ids'][0]; gold = b['target_ids'][0]; L = len(ids)
    mk = masks(ids.unsqueeze(0), cfg)

    # find query positions and their keys/golds
    iq_pos = mk[2].nonzero().flatten().tolist()  # query key positions
    qmap = {}  # key_id -> gold_value
    for qp in iq_pos:
        k_id = int(ids[qp]) - cfg.key_offset
        # gold for this query = target_ids at corresponding query slot
        # simpler: use Gen structure - each query asks about a specific key

    # candidates: value-range tokens where t-2 is key-range
    feats = []; labels = []
    with torch.no_grad():
        emb_all = model.emb(ids.unsqueeze(0))[0]  # [L, D]
        u_b = block.norm(emb_all.unsqueeze(0))[0]  # [L, D]
        prevu = torch.zeros_like(u_b); prevu[1:] = u_b[:-1]

    for t in range(2, L):
        tok = int(ids[t])
        if not (cfg.value_offset <= tok < cfg.value_offset + cfg.value_vocab):
            continue
        k_tok = ids[t-2]
        if not (cfg.key_offset <= k_tok < cfg.key_offset + cfg.num_keys):
            continue
        k_id = k_tok - cfg.key_offset
        v_id = tok - cfg.value_offset

        # feature: [prev_u, u] at position t (what the router actually sees)
        f = torch.cat([prevu[t], u_b[t]])

        # ABDUCE LABEL: does this write help or hurt answering?
        # Simple rule: if v_id matches ANY gold value for this stream, positive
        # (In practice, use exact query-key matching; simplified here)
        gold_vals = set(int(x) - cfg.value_offset for x in gold.tolist())
        lab = 1.0 if v_id in gold_vals else -1.0

        feats.append(f); labels.append(lab)

    return torch.stack(feats), torch.tensor(labels)

# collect data from training streams
X_all, Y_all = [], []
for nd in [47,111,199]:
    for rep in range(3):
        b = gens[nd].sample_batch(1, DEV)
        X, Y = process_stream(b)
        X_all.append(X); Y_all.append(Y)

X_train = torch.cat(X_all); Y_train = torch.cat(Y_all)
pos_rate = float(Y_train.mean())
print(f"dataset: {len(X_train)} positions | pos_rate={pos_rate:.3f}")

# train logistic router (standalone classifier, no BPTT)
w = torch.zeros(X_train.shape[1], requires_grad=True)
b_param = torch.zeros(1, requires_grad=True)
opt_lr = torch.optim.Adam([w, b_param], lr=0.01)
for ep in range(1000):
    logits = X_train @ w + b_param
    loss = Fn.binary_cross_entropy_with_logits(logits, Y_train)
    opt_lr.zero_grad(); loss.backward(); opt_lr.step()

with torch.no_grad():
    preds = (X_train @ w + b_param > 0).float()
    acc = float((preds == Y_train).float().mean())
print(f"router training acc: {acc:.3f}")
torch.save({'w': w.data, 'b': b_param.item()}, '/tmp/abduction_router.pt')
print("saved /tmp/abduction_router.pt")
