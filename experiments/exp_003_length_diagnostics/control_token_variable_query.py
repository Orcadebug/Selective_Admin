from __future__ import annotations
import argparse,json,random,time
from typing import Iterable
import torch
import torch.nn.functional as F
from experiments.exp_001_sparse_write_router.data import TokenType, token_type_gate_means
from experiments.exp_003_length_diagnostics.control_token_selective_copy import Config, ControlTokenMemory, ce_all, target_from_visible, dev

class VariableQueryGen:
    def __init__(self,cfg:Config,seed=0,min_post_frac=0.25,max_post_frac=0.75):
        self.cfg=cfg; self.g=torch.Generator().manual_seed(seed); self.min_post_frac=min_post_frac; self.max_post_frac=max_post_frac
    def sample_batch(self,batch_size,device):
        c=self.cfg; toks=torch.empty(batch_size,c.seq_len,dtype=torch.long); types=torch.empty_like(toks); targets=torch.empty(batch_size,c.num_queries,dtype=torch.long)
        lo=int(c.num_distractors*self.min_post_frac); hi=int(c.num_distractors*self.max_post_frac)
        for b in range(batch_size):
            slots=(torch.arange(c.num_slots)+c.slot_offset).tolist(); vals=(torch.randperm(c.payload_vocab,generator=self.g)[:c.num_slots]+c.payload_offset).tolist(); pairs=list(zip(slots,vals))
            store_blocks=[([c.store_id,s,v],[int(TokenType.distractor),int(TokenType.key),int(TokenType.value)]) for s,v in pairs]
            ds=torch.randint(0,c.distractor_vocab,(c.num_distractors,),generator=self.g).tolist()
            # Per-example query placement: each example gets its own number of distractors
            # after the query block, so query locations are genuinely unaligned across batch.
            n_post=int(torch.randint(lo,max(lo+1,hi+1),(1,),generator=self.g).item()) if c.num_distractors>0 else 0
            pre_ds=ds[:c.num_distractors-n_post]; post_ds=ds[c.num_distractors-n_post:]
            prefix=store_blocks+[([d],[int(TokenType.distractor)]) for d in pre_ds]
            seq=[]; typ=[]
            for i in torch.randperm(len(prefix),generator=self.g).tolist(): ids,ts=prefix[i]; seq+=ids; typ+=ts
            for qi,j in enumerate(torch.randperm(c.num_slots,generator=self.g)[:c.num_queries].tolist()):
                seq += [c.query_id,pairs[j][0]]; typ += [int(TokenType.distractor),int(TokenType.query)]; targets[b,qi]=pairs[j][1]
            for d in post_ds:
                seq.append(d); typ.append(int(TokenType.distractor))
            toks[b]=torch.tensor(seq); types[b]=torch.tensor(typ)
        return {'token_ids':toks.to(device),'token_type_ids':types.to(device),'target_ids':targets.to(device)}

def forward_variable_queries(model: ControlTokenMemory, tok: torch.Tensor, hard_write_threshold=None):
    """ControlTokenMemory forward pass that supports per-example unaligned query positions.

    The base model stores logits by timestep whenever any batch item is a query, which
    assumes query positions are aligned across examples. Here each example maintains a
    query counter and writes its own logits into [B, num_queries, vocab].
    """
    B,L=tok.shape; c=model.cfg; h=model.norm(model.emb(tok)); is_key,is_value,is_query=model.masks(tok)
    mem=torch.zeros(B,c.d_key,c.d_value,device=tok.device,dtype=h.dtype); pending=torch.zeros(B,c.d_key,device=tok.device,dtype=h.dtype)
    gates=[]; q_logits=torch.zeros(B,c.num_queries,c.vocab_size,device=tok.device,dtype=h.dtype); q_count=torch.zeros(B,device=tok.device,dtype=torch.long)
    ba_all=torch.arange(B,device=tok.device)
    for t in range(L):
        ht=h[:,t]; k=torch.tanh(model.key(ht)); v=torch.tanh(model.val(ht)); q=torch.tanh(model.query(ht))
        gate=torch.ones(B,device=tok.device,dtype=h.dtype) if not model.routed else torch.sigmoid(model.router(ht).squeeze(-1))
        gate=gate*(~is_query[:,t]).to(gate.dtype)
        if hard_write_threshold is not None: gate=(gate>=hard_write_threshold).to(gate.dtype)
        qmask=is_query[:,t]
        if qmask.any():
            rows=ba_all[qmask]; cols=q_count[qmask]; q_logits[rows,cols]=model.out(torch.bmm(q[rows].unsqueeze(1),mem[rows]).squeeze(1)); q_count[rows]+=1
        uk=torch.where(is_value[:,t,None],pending,k); read=torch.bmm(uk.unsqueeze(1),mem).squeeze(1); delta=v-read
        mem=mem+gate[:,None,None]*torch.bmm(uk.unsqueeze(2),delta.unsqueeze(1))/float(c.d_key)
        pending=torch.where(is_key[:,t,None],k,pending); gates.append(gate)
    if not bool((q_count==c.num_queries).all()):
        raise RuntimeError(f'bad query count: {q_count.detach().cpu().tolist()} expected {c.num_queries}')
    return {'all_query_logits':q_logits,'write_gate':torch.stack(gates,1)}

@torch.no_grad()
def evaluate(model,c,batch,steps,device,seed,thr,min_post_frac,max_post_frac):
    gen=VariableQueryGen(c,seed,min_post_frac,max_post_frac); acc=[]; exact=[]; wr=[]; key=[]; val=[]; fact=[]; dist=[]
    for _ in range(steps):
        b=gen.sample_batch(batch,device); out=forward_variable_queries(model,b['token_ids'],thr); pred=out['all_query_logits'].argmax(-1); ok=pred==b['target_ids']; g=token_type_gate_means(out['write_gate'],b['token_type_ids'])
        acc.append(float(ok.float().mean())); exact.append(float(ok.all(1).float().mean())); wr.append(float(out['write_gate'].mean())); key.append(g['gate_on_key']); val.append(g['gate_on_value']); fact.append(g['gate_on_fact']); dist.append(g['gate_on_distractor'])
    m=lambda xs:float(sum(xs)/len(xs)); return {'seq_len':c.seq_len,'num_distractors':c.num_distractors,'query_accuracy':m(acc),'exact_match':m(exact),'write_rate':m(wr),'gate_on_key':m(key),'gate_on_value':m(val),'gate_on_fact':m(fact),'gate_on_distractor':m(dist),'query_acc_per_write':m(acc)/max(m(wr),1e-6)}

def run(args):
    torch.manual_seed(args.seed); random.seed(args.seed); device=dev(args.device); max_nd=max(args.train_distractors+args.eval_distractors); base=Config(args.num_slots,args.num_queries,max_nd,args.distractor_vocab,args.payload_vocab)
    results={'device':str(device),'control_tokens':True,'variable_query_position':True,'per_example_query_positions':True,'train_distractors':args.train_distractors,'route_supervision':args.route_supervision,'post_frac':[args.min_post_frac,args.max_post_frac]}
    gens={nd:VariableQueryGen(Config(args.num_slots,args.num_queries,nd,args.distractor_vocab,args.payload_vocab),args.seed+nd,args.min_post_frac,args.max_post_frac) for nd in args.train_distractors}
    for name,routed in [('baseline',False),('routed',True)]:
        if name not in args.models: continue
        model=ControlTokenMemory(base,routed).to(device); opt=torch.optim.Adam(model.parameters(),lr=args.lr); losses=[]; t0=time.perf_counter()
        for _ in range(args.steps):
            nd=random.choice(args.train_distractors); c=Config(args.num_slots,args.num_queries,nd,args.distractor_vocab,args.payload_vocab); b=gens[nd].sample_batch(args.batch_size,device); out=forward_variable_queries(model,b['token_ids']); loss=ce_all(out['all_query_logits'],b['target_ids'])
            if routed:
                loss=loss+args.lambda_write*out['write_gate'].mean()
                if args.route_supervision>0: loss=loss+args.route_supervision*F.binary_cross_entropy(out['write_gate'],target_from_visible(b,c,out['write_gate'].dtype))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(float(loss.item()))
        if device.type=='cuda': torch.cuda.synchronize()
        evals=[evaluate(model,Config(args.num_slots,args.num_queries,nd,args.distractor_vocab,args.payload_vocab),args.batch_size,args.eval_steps,device,args.seed+1000+nd,args.hard_threshold if routed else None,args.min_post_frac,args.max_post_frac) for nd in args.eval_distractors]
        results[name]={'train_loss':sum(losses)/len(losses),'train_ms_per_step':(time.perf_counter()-t0)*1000/args.steps,'evals':evals}
    return results

def parser():
    p=argparse.ArgumentParser(); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--models',nargs='+',default=['baseline','routed']); p.add_argument('--steps',type=int,default=800); p.add_argument('--batch-size',type=int,default=8); p.add_argument('--eval-steps',type=int,default=4); p.add_argument('--num-slots',type=int,default=8); p.add_argument('--num-queries',type=int,default=4); p.add_argument('--train-distractors',nargs='+',type=int,default=[47,111,239,495,1007]); p.add_argument('--eval-distractors',nargs='+',type=int,default=[1007,2031]); p.add_argument('--distractor-vocab',type=int,default=2048); p.add_argument('--payload-vocab',type=int,default=64); p.add_argument('--lambda-write',type=float,default=.035); p.add_argument('--route-supervision',type=float,default=.05); p.add_argument('--hard-threshold',type=float,default=.1); p.add_argument('--lr',type=float,default=3e-3); p.add_argument('--seed',type=int,default=0); p.add_argument('--min-post-frac',type=float,default=.25); p.add_argument('--max-post-frac',type=float,default=.75); return p

def main(argv:Iterable[str]|None=None): print(json.dumps(run(parser().parse_args(argv)),indent=2,sort_keys=True))
if __name__=='__main__': main()
