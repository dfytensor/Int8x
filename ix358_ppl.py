"""INT8-X (3,5,8) ppl + generation test."""
import sys, os, time, math, gc
os.environ['PYTHONUTF8'] = '1'; sys.setrecursionlimit(10000)
import pandas
import torch, torch.nn as nn, torch.nn.functional as TF
from transformers import LlamaForCausalLM, AutoTokenizer
from datasets import load_dataset
import triton, triton.language as tl

MD = r'F:\dg_minicpm5\hf_cache\models--openbmb--MiniCPM5-1B\snapshots\4e9de7a0778dc1c362e983e6858f0e77542cbdca'
DEV = torch.device('cuda:0'); MAX_LEN = 256

def pbs(vals, b):
    nbits = vals.numel() * b; pad = (-nbits) % 32
    if pad: vals = torch.cat([vals, vals.new_zeros(pad)])
    bits = ((vals.unsqueeze(-1) >> torch.arange(b)) & 1).to(torch.int64).reshape(-1)
    nw = (bits.numel() + 31) // 32
    if nw * 32 > bits.numel(): bits = torch.cat([bits, torch.zeros(nw*32-bits.numel(), dtype=torch.int64)])
    return (bits.reshape(nw, 32) << torch.arange(32, dtype=torch.int64)).sum(-1).to(torch.int32)

@triton.jit
def _ix358_kernel(out_ptr, b1_ptr, b2_ptr, l1_ptr, l2_ptr, l3_ptr,
                  b1_blk_ptr, b2_blk_ptr, scale_ptr, N: tl.constexpr, BLK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK); mask = offs < N
    b1_word = offs // 32; b1_bit = offs % 32
    b1_val = tl.load(b1_ptr + b1_word, mask=mask, other=0)
    is_l1_bit = ((b1_val >> b1_bit) & 1).to(tl.int32)
    l1_before = tl.load(b1_blk_ptr + pid)
    l1_local = tl.cumsum(is_l1_bit, axis=0) - 1
    l1_rank = l1_before + l1_local
    l1_rank = tl.where(is_l1_bit == 1, l1_rank, 0)
    # L1: 3-bit (uint32 logical shift!)
    bp1 = l1_rank * 3; w1i = bp1 // 32; s1 = bp1 % 32
    w1a = tl.load(l1_ptr + w1i, mask=mask, other=0).to(tl.uint32)
    c1 = (s1 + 3) > 32
    w1b = tl.where(c1, tl.load(l1_ptr + w1i + 1, mask=mask, other=0).to(tl.uint32), tl.zeros((BLK,), tl.uint32))
    l1v = tl.where(c1, ((w1a >> s1) | (w1b << (32 - s1))) & 0x7, (w1a >> s1) & 0x7).to(tl.int32) - 3
    # Non-L1
    nl1_bit = 1 - is_l1_bit
    nl1_before = pid * BLK - l1_before
    nl1_local = tl.cumsum(nl1_bit, axis=0) - 1
    nl1_rank = nl1_before + nl1_local
    nl1_rank = tl.where(nl1_bit == 1, nl1_rank, 0)
    # B2
    b2w = nl1_rank // 32; b2b = nl1_rank % 32
    b2v = tl.load(b2_ptr + b2w, mask=mask, other=0)
    is_l2_bit = tl.where(nl1_bit == 1, ((b2v >> b2b) & 1).to(tl.int32), 0)
    b2_before = tl.load(b2_blk_ptr + pid)
    b2_local = tl.cumsum(is_l2_bit, axis=0) - 1
    b2_rank = b2_before + b2_local
    b2_rank = tl.where(is_l2_bit == 1, b2_rank, 0)
    # L2: 5-bit (uint32 logical shift!)
    bp2 = b2_rank * 5; w2i = bp2 // 32; s2 = bp2 % 32
    w2a = tl.load(l2_ptr + w2i, mask=mask, other=0).to(tl.uint32)
    c2 = (s2 + 5) > 32
    w2b = tl.where(c2, tl.load(l2_ptr + w2i + 1, mask=mask, other=0).to(tl.uint32), tl.zeros((BLK,), tl.uint32))
    l2v = tl.where(c2, ((w2a >> s2) | (w2b << (32 - s2))) & 0x1F, (w2a >> s2) & 0x1F).to(tl.int32) - 15
    # L3: separate cumsum for correct rank
    is_l3_bit = tl.where(nl1_bit == 1, 1 - is_l2_bit, 0).to(tl.int32)
    nl1_total_before = pid * BLK - l1_before
    l3_total_before = nl1_total_before - b2_before
    l3_local = tl.cumsum(is_l3_bit, axis=0) - 1
    l3r = l3_total_before + l3_local
    l3r = tl.where(is_l3_bit == 1, l3r, 0)
    l3r_safe = tl.where(l3r < 0, 0, l3r)
    l3v = tl.load(l3_ptr + l3r_safe, mask=mask, other=0).to(tl.int32) - 127
    # Select
    val = tl.where(is_l1_bit == 1, l1v, tl.where(is_l2_bit == 1, l2v, l3v))
    sc = tl.load(scale_ptr).to(tl.float32)
    w = (val.to(tl.float32) * sc).to(tl.bfloat16)
    tl.store(out_ptr + offs, w, mask=mask)

@torch.no_grad()
def ix358_quant(w):
    of, inf = w.shape; N = of * inf
    scale = w.abs().max().clamp(min=1e-8) / 127.0
    i8 = (w.float()/scale).round().clamp(-127,127).to(torch.int8).reshape(-1).cpu()
    is_l1 = i8.abs() <= 3; is_l2 = (i8.abs() > 3) & (i8.abs() <= 15)
    n1 = is_l1.sum().item(); n2 = is_l2.sum().item(); n3 = N-n1-n2
    l1_pk = pbs((i8[is_l1]+3).to(torch.int32), 3) if n1 else torch.zeros(0,dtype=torch.int32)
    l2_pk = pbs((i8[is_l2]+15).to(torch.int32), 5) if n2 else torch.zeros(0,dtype=torch.int32)
    l3_rw = (i8[i8.abs()>15]+127).to(torch.uint8) if n3 else torch.zeros(0,dtype=torch.uint8)
    b1_pk = pbs(is_l1.to(torch.int32), 1)
    b2_d = is_l2[~is_l1]
    b2_pk = pbs(b2_d.to(torch.int32), 1) if (n2+n3) else torch.zeros(0,dtype=torch.int32)
    total = l1_pk.numel()*4+l2_pk.numel()*4+l3_rw.numel()+b1_pk.numel()*4+b2_pk.numel()*4+2
    return {'l1':l1_pk,'l2':l2_pk,'l3':l3_rw,'b1':b1_pk,'b2':b2_pk,
            'n1':n1,'n2':n2,'n3':n3,'scale':scale.bfloat16(),
            'out_f':of,'in_f':inf,'N':N,'total':total}

class IX358(nn.Module):
    def __init__(self, p, w_buf):
        super().__init__()
        self.out_f, self.in_f, self.N = p['out_f'], p['in_f'], p['N']
        self.n1, self.n2, self.n3 = p['n1'], p['n2'], p['n3']
        self.register_buffer('l1', p['l1'].cuda()); self.register_buffer('l2', p['l2'].cuda())
        self.register_buffer('l3', p['l3'].cuda()); self.register_buffer('b1', p['b1'].cuda())
        self.register_buffer('b2', p['b2'].cuda()); self.register_buffer('scale', p['scale'].cuda())
        self._buf = w_buf; self.BLK = 1024; self._init_blk()
    def _init_blk(self):
        N = self.N; dev = self.b1.device; BLK = self.BLK; n_blk = (N+BLK-1)//BLK
        pos = torch.arange(N, device=dev, dtype=torch.long)
        b1b = (self.b1[pos//32] >> (pos%32)) & 1
        b1_per = b1b.view(n_blk, BLK).sum(dim=1).to(torch.int32)
        self.b1_blk = torch.zeros(n_blk, dtype=torch.int32, device=dev)
        if n_blk > 1: self.b1_blk[1:] = b1_per.cumsum(0)[:-1]
        # B2 block prefix
        non_l1 = (1 - b1b).bool()
        n_non = self.n2 + self.n3
        self.b2_blk = torch.zeros(n_blk, dtype=torch.int32, device=dev)
        if n_non > 0:
            pos2 = torch.arange(n_non, device=dev, dtype=torch.long)
            b2_bits = (self.b2[pos2//32] >> (pos2%32)) & 1
            b2_cum = b2_bits.cumsum(0).to(torch.int32)
            for i in range(1, n_blk):
                blk_start = i * BLK
                nl1_before = int((1 - b1b[:blk_start].to(torch.int32)).sum().item())
                self.b2_blk[i] = b2_cum[max(0, nl1_before-1)].item() if nl1_before > 0 else 0
    def forward(self, x):
        N = self.N; out = self._buf[:N].view(-1); n_blk = (N+self.BLK-1)//self.BLK
        _ix358_kernel[(n_blk,)](out, self.b1, self.b2, self.l1, self.l2, self.l3,
                                self.b1_blk, self.b2_blk, self.scale, N, BLK=self.BLK)
        return TF.linear(x, out.view(self.out_f, self.in_f), None)

def load_wt():
    ds = load_dataset('wikitext','wikitext-2-raw-v1', cache_dir=r'F:\hf_cache\datasets')
    tr = [d['text'] for d in ds['train'] if d['text'].strip() and len(d['text'])>100]
    te = [d['text'] for d in ds['test'] if d['text'].strip() and len(d['text'])>100]
    return tr, te

@torch.no_grad()
def ppl(model, texts, tok, mx=50):
    model.eval(); tl, tt = 0.0, 0
    for i,t in enumerate(texts[:mx]):
        ids = tok(t, return_tensors='pt',truncation=True,max_length=MAX_LEN)['input_ids'].to(DEV)
        if ids.size(1)<4: continue
        out = model(ids); lg = out.logits[:,:-1].reshape(-1, out.logits.size(-1))
        tl += TF.cross_entropy(lg, ids[:,1:].reshape(-1), reduction='sum').item()
        tt += ids[:,1:].numel()
    return math.exp(tl/max(tt,1))

@torch.no_grad()
def gen(model, tok, prompt, mx=60):
    ids = tok(prompt, return_tensors='pt')['input_ids'].cuda()
    for _ in range(mx):
        nid = model(ids).logits[0,-1].argmax().item()
        ids = torch.cat([ids, torch.tensor([[nid]],device='cuda')],dim=1)
        if nid==tok.eos_token_id: break
    return tok.decode(ids[0], skip_special_tokens=True)


print('=== INT8-X (3,5,8) PPL + Generation ===', flush=True)
train, test = load_wt()
tok = AutoTokenizer.from_pretrained(MD); tok.pad_token = tok.eos_token

# bf16 baseline
gc.collect(); m = LlamaForCausalLM.from_pretrained(MD, torch_dtype=torch.bfloat16).cuda()
pb = ppl(m, test, tok)
print(f'bf16 ppl={pb:.2f}', flush=True)
# bf16 generation
for p in ['The theory of relativity states that', '人工智能是', '法国的首都是']:
    g = gen(m, tok, p); print(f'  [{p}] {g[:100]}', flush=True)

# Apply INT8-X
max_w = max(mod.weight.numel() for n,mod in m.named_modules()
            if isinstance(mod,nn.Linear) and mod.weight.numel()>1000 and 'embed' not in n and 'lm_head' not in n)
shared_buf = torch.zeros(max_w, dtype=torch.bfloat16, device='cuda')
for name, mod in m.named_modules():
    if isinstance(mod, nn.Linear) and mod.weight.numel() > 1000 and not any(s in name for s in ['lm_head','embed']):
        p = ix358_quant(mod.weight.data)
        parts = name.split('.'); parent = m
        for pp in parts[:-1]: parent = getattr(parent, pp)
        setattr(parent, parts[-1], IX358(p, shared_buf))
m.eval()
px = ppl(m, test, tok)
print(f'\nINT8-X ppl={px:.2f} (delta={px-pb:+.2f})', flush=True)
for p in ['The theory of relativity states that', '人工智能是', '法国的首都是',
          'Artificial intelligence is', 'Machine learning models',
          '相对论认为', '气候变化是', 'Climate change is']:
    g = gen(m, tok, p); print(f'  [{p}] {g[:100]}', flush=True)
del m; gc.collect(); torch.cuda.empty_cache()
