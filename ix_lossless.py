"""INT8-X Lossless: 定长 5-bit 主表 + 稀疏 outlier 表.
========================================================
bf16 → INT8(有损) → 5bit packed + outlier(无损还原INT8) → Triton 并行解码
"""
import sys, os, time, math, gc
os.environ['PYTHONUTF8'] = '1'; sys.setrecursionlimit(10000)
import pandas
import torch, torch.nn as nn, torch.nn.functional as TF
from transformers import LlamaForCausalLM, AutoTokenizer
import triton, triton.language as tl

MD = r'F:\dg_minicpm5\hf_cache\models--openbmb--MiniCPM5-1B\snapshots\4e9de7a0778dc1c362e983e6858f0e77542cbdca'
MAX_VAL = 15  # 5-bit signed: [-16, 15]

def pbs(vals, b):
    nbits = vals.numel() * b; pad = (-nbits) % 32
    if pad: vals = torch.cat([vals, vals.new_zeros(pad)])
    bits = ((vals.unsqueeze(-1) >> torch.arange(b)) & 1).to(torch.int64).reshape(-1)
    nw = (bits.numel() + 31) // 32
    if nw * 32 > bits.numel(): bits = torch.cat([bits, torch.zeros(nw * 32 - bits.numel(), dtype=torch.int64)])
    return (bits.reshape(nw, 32) << torch.arange(32, dtype=torch.int64)).sum(-1).to(torch.int32)

@torch.no_grad()
def ix_lossless_quant(w, max_val=MAX_VAL):
    """bf16 weight → INT8 → 5-bit packed + outlier (lossless for INT8)."""
    of, inf = w.shape; N = of * inf
    scale = w.abs().max().clamp(min=1e-8) / 127.0
    i8 = (w.float() / scale).round().clamp(-127, 127).to(torch.int8).reshape(-1)
    
    # Split: in-range vs outlier
    in_range = i8.abs() <= max_val
    # Main: 5-bit signed → unsigned [0, 31]
    main_val = (i8.clamp(-max_val-1, max_val) + max_val + 1).to(torch.uint8).cpu()
    main_packed = pbs(main_val.to(torch.int32), 5)
    
    # Outlier: exact int8 values
    n_ol = (~in_range).sum().item()
    if n_ol > 0:
        ol_pos = (~in_range).nonzero(as_tuple=True)[0].to(torch.int32)
        ol_val = i8[~in_range].to(torch.int8)
    else:
        ol_pos = torch.zeros(0, dtype=torch.int32); ol_val = torch.zeros(0, dtype=torch.int8)
    
    total = main_packed.numel() * 4 + ol_pos.numel() * 5 + 2  # packed + outlier(4B pos + 1B val) + scale(2B)
    return {'main_packed': main_packed.cpu(), 'ol_pos': ol_pos.cpu(), 'ol_val': ol_val.cpu(),
            'scale': scale.bfloat16().cpu(), 'out_f': of, 'in_f': inf, 'n_ol': n_ol,
            'max_val': max_val, 'total': total, 'N': N}


@triton.jit
def _ix5_decode(main_ptr, scale_ptr, out_ptr,
                N: tl.constexpr, MAX_VAL: tl.constexpr, BLK: tl.constexpr):
    """Triton decode: 5-bit unpack → reconstruct INT8 → × scale → bf16."""
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    mask = offs < N
    
    # Extract 5-bit value from packed stream
    bit_pos = offs * 5
    word_idx = bit_pos // 32
    bit_shift = bit_pos % 32
    w1 = tl.load(main_ptr + word_idx, mask=mask, other=0)
    cross = (bit_shift + 5) > 32
    w2 = tl.where(cross, tl.load(main_ptr + word_idx + 1, mask=mask, other=0),
                  tl.zeros((BLK,), tl.int32))
    Z = tl.zeros((BLK,), tl.int32)
    raw = tl.where(cross,
        (w1.to(tl.uint32) >> bit_shift) | (w2.to(tl.uint32) << (32 - bit_shift)),
        w1.to(tl.uint32) >> bit_shift)
    val_u5 = (raw & 0x1F).to(tl.int32)
    # Unsigned → signed: subtract (MAX_VAL + 1)
    i8_val = val_u5 - (MAX_VAL + 1)
    
    # Load scale (per-tensor for simplicity)
    sc = tl.load(scale_ptr).to(tl.float32)
    w = (i8_val.to(tl.float32) * sc).to(tl.bfloat16)
    tl.store(out_ptr + offs, w, mask=mask)


class IXLosslessLinear(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.out_f, self.in_f = p['out_f'], p['in_f']
        self.max_val = p['max_val']
        self.register_buffer('main_packed', p['main_packed'].cuda())
        self.register_buffer('ol_pos', p['ol_pos'].cuda())
        self.register_buffer('ol_val', p['ol_val'].cuda())
        self.register_buffer('scale', p['scale'].cuda())
    
    def forward(self, x):
        N = self.out_f * self.in_f
        out = torch.empty(self.out_f, self.in_f, dtype=torch.bfloat16, device='cuda')
        BLK = 1024; grid = (triton.cdiv(N, BLK),)
        _ix5_decode[grid](self.main_packed, self.scale, out.reshape(-1),
                          N, MAX_VAL=self.max_val, BLK=BLK)
        # Outlier fix (PyTorch scatter, fast — only 4% of elements)
        if self.ol_pos.numel() > 0:
            i8_full = (out.reshape(-1).view(torch.int16).to(torch.int32) >> 0)  # dummy
            # Actually: overwrite outlier positions with correct values
            pos = self.ol_pos.to(torch.long)
            vals = self.ol_val.float() * self.scale.float()
            out.reshape(-1)[pos] = vals.to(torch.bfloat16)
        return TF.linear(x, out, None)


@torch.no_grad()
def bench(model, tok, pt="Hello " * 10, nw=5, nr=20):
    ids = tok(pt, return_tensors='pt')['input_ids'].cuda(); model.eval()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(nw): model(ids)
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(nr): model(ids)
    torch.cuda.synchronize()
    return (time.time() - t0) / nr * 1000, torch.cuda.max_memory_allocated() / 1e9


print('=== INT8-X Lossless: 5bit + outlier ===', flush=True)
tok = AutoTokenizer.from_pretrained(MD)

# bf16 baseline
gc.collect(); torch.cuda.reset_peak_memory_stats()
m_bf16 = LlamaForCausalLM.from_pretrained(MD, torch_dtype=torch.bfloat16).cuda()
ms_b, mem_b = bench(m_bf16, tok)
nw = sum(p.numel()*2 for p in m_bf16.parameters() if p.dtype==torch.bfloat16) / 1e9
print(f'bf16: fwd={ms_b:.0f}ms mem={mem_b:.1f}GB wt={nw*1e3:.0f}MB', flush=True)
del m_bf16; gc.collect(); torch.cuda.empty_cache()

# INT8-X Lossless deploy
gc.collect(); torch.cuda.reset_peak_memory_stats()
m = LlamaForCausalLM.from_pretrained(MD, torch_dtype=torch.bfloat16).cuda()
total_packed, total_ol, n_lin = 0, 0, 0
for name, mod in m.named_modules():
    if isinstance(mod, nn.Linear) and mod.weight.numel() > 1000 and not any(s in name for s in ['lm_head','embed']):
        p = ix_lossless_quant(mod.weight.data)
        parts = name.split('.'); parent = m
        for pp in parts[:-1]: parent = getattr(parent, pp)
        setattr(parent, parts[-1], IXLosslessLinear(p))
        total_packed += p['total']; total_ol += p['n_ol']; n_lin += 1
m.eval()

packed_mb = total_packed / 1e6
ol_pct = total_ol / (nw * 1e9 / 2) * 100
print(f'{n_lin} layers: {packed_mb:.0f}MB packed ({nw*1e3/packed_mb:.1f}x vs bf16) outliers={total_ol/1e6:.1f}M ({ol_pct:.1f}%)', flush=True)

ms_x, mem_x = bench(m, tok, nw=3, nr=10)
print(f'INT8-X: fwd={ms_x:.0f}ms mem={mem_x:.1f}GB', flush=True)

print(f'\n{"Mode":<20}{"Fwd":>8}{"GPU":>8}{"Store":>10}{"vs bf16":>8}')
print(f'{"bf16":<20}{ms_b:>7.0f}ms{mem_b:>7.1f}GB{nw*1e3:>9.0f}MB{"1.0x":>8}')
print(f'{"INT8-X Lossless":<20}{ms_x:>7.0f}ms{mem_x:>7.1f}GB{packed_mb:>9.0f}MB{nw*1e3/packed_mb:>7.1f}x')
del m; gc.collect(); torch.cuda.empty_cache()
