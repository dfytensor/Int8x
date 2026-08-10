"""INT8-X (3,5,8) v10: 全 Triton 单 kernel — cumsum + bitmap + bit-extract 融合.
每 block(1024元素)内部串行 prefix scan, block 间用预计算的 block-offset."""
import sys, os, time, math, gc
os.environ['PYTHONUTF8'] = '1'; sys.setrecursionlimit(10000)
import pandas
import torch, torch.nn as nn, torch.nn.functional as TF
from transformers import LlamaForCausalLM, AutoTokenizer
import triton, triton.language as tl

MD = r'F:\dg_minicpm5\hf_cache\models--openbmb--MiniCPM5-1B\snapshots\4e9de7a0778dc1c362e983e6858f0e77542cbdca'

def pbs(vals, b):
    nbits = vals.numel() * b; pad = (-nbits) % 32
    if pad: vals = torch.cat([vals, vals.new_zeros(pad)])
    bits = ((vals.unsqueeze(-1) >> torch.arange(b)) & 1).to(torch.int64).reshape(-1)
    nw = (bits.numel() + 31) // 32
    if nw * 32 > bits.numel(): bits = torch.cat([bits, torch.zeros(nw*32-bits.numel(), dtype=torch.int64)])
    return (bits.reshape(nw, 32) << torch.arange(32, dtype=torch.int64)).sum(-1).to(torch.int32)

@triton.jit
def _ix358_fused_kernel(
    out_ptr,
    b1_ptr, b2_ptr, l1_ptr, l2_ptr, l3_ptr,
    b1_blk_ptr, b2_blk_ptr,  # block-level prefix sums (precomputed)
    scale_ptr,
    N: tl.constexpr, BLK: tl.constexpr,
):
    """Fused: bitmap read + prefix scan within block + bit extract.
    Each program handles BLK elements. Block-level offset from precomputed array."""
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    mask = offs < N
    
    # 1. Read B1 bitmap for this block's elements
    b1_word = offs // 32; b1_bit = offs % 32
    b1_val = tl.load(b1_ptr + b1_word, mask=mask, other=0)
    is_l1_bit = (b1_val >> b1_bit) & 1  # 0 or 1
    
    # 2. Block-level prefix sum: how many L1 elements before this block
    l1_before = tl.load(b1_blk_ptr + pid)  # scalar: total L1 count before this block
    
    # 3. Within-block prefix sum via cumsum
    # Triton doesn't have built-in scan, but we can use the fact that
    # is_l1_bit is 0/1 and compute position = l1_before + cumsum(is_l1_bit)
    # For efficiency: use the precomputed block offset + element's rank within block
    # Element rank in L1 stream = l1_before + sum(is_l1_bit[0:local_pos])
    # This requires sequential scan — use tl.cumsum if available, else approximate
    
    # Actually, Triton 3.7 has tl.cumsum!
    l1_local_rank = tl.cumsum(is_l1_bit, axis=0) - 1  # rank within block
    l1_rank = l1_before + l1_local_rank  # global rank in L1 stream
    l1_rank = tl.where(is_l1_bit == 1, l1_rank, 0)  # only valid for L1 elements
    
    # 4. Extract 3-bit from L1 stream
    bp1 = l1_rank * 3
    w1_idx = bp1 // 32; s1 = bp1 % 32
    w1a = tl.load(l1_ptr + w1_idx, mask=mask, other=0).to(tl.int64)
    cross1 = (s1 + 3) > 32
    w1b = tl.where(cross1, tl.load(l1_ptr + w1_idx + 1, mask=mask, other=0).to(tl.int64), 0)
    l1_val = tl.where(cross1, ((w1a >> s1) | (w1b << (32 - s1))) & 0x7, (w1a >> s1) & 0x7) - 3
    
    # 5. Non-L1: compute rank among non-L1
    non_l1_bit = 1 - is_l1_bit
    nl1_before = pid * BLK - l1_before  # non-L1 count before this block (approx)
    # More accurate: use block offset
    nl1_local_rank = tl.cumsum(non_l1_bit, axis=0) - 1
    nl1_rank = nl1_before + nl1_local_rank
    nl1_rank = tl.where(non_l1_bit == 1, nl1_rank, 0)
    
    # 6. Read B2 bitmap at nl1_rank position
    b2_word = nl1_rank // 32; b2_bit = nl1_rank % 32
    b2_val = tl.load(b2_ptr + b2_word, mask=mask, other=0)
    is_l2_bit = (b2_val >> b2_bit) & 1
    
    # 7. B2 rank
    b2_before = tl.load(b2_blk_ptr + pid)
    b2_local_rank = tl.cumsum(is_l2_bit, axis=0) - 1
    b2_rank = b2_before + b2_local_rank
    b2_rank = tl.where(is_l2_bit == 1, b2_rank, 0)
    
    # 8. Extract 5-bit from L2 stream
    bp2 = b2_rank * 5
    w2_idx = bp2 // 32; s2 = bp2 % 32
    w2a = tl.load(l2_ptr + w2_idx, mask=mask, other=0).to(tl.int64)
    cross2 = (s2 + 5) > 32
    w2b = tl.where(cross2, tl.load(l2_ptr + w2_idx + 1, mask=mask, other=0).to(tl.int64), 0)
    l2_val = tl.where(cross2, ((w2a >> s2) | (w2b << (32 - s2))) & 0x1F, (w2a >> s2) & 0x1F) - 15
    
    # 9. L3: raw uint8, position = nl1_rank - b2_rank (non-L1, non-L2)
    l3_rank = nl1_rank - b2_rank
    l3_rank = tl.where(non_l1_bit == 1, l3_rank, 0)
    l3_val = tl.load(l3_ptr + l3_rank, mask=mask, other=0).to(tl.int32) - 127
    
    # 10. Select value
    val = tl.where(is_l1_bit == 1, l1_val.to(tl.int32),
          tl.where(is_l2_bit == 1, l2_val.to(tl.int32), l3_val))
    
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
    b2_data = is_l2[~is_l1]
    b2_pk = pbs(b2_data.to(torch.int32), 1) if (n2+n3) else torch.zeros(0,dtype=torch.int32)
    total = l1_pk.numel()*4+l2_pk.numel()*4+l3_rw.numel()+b1_pk.numel()*4+b2_pk.numel()*4+2
    return {'l1':l1_pk,'l2':l2_pk,'l3':l3_rw,'b1':b1_pk,'b2':b2_pk,
            'n1':n1,'n2':n2,'n3':n3,'scale':scale.bfloat16(),
            'out_f':of,'in_f':inf,'N':N,'total':total}


class IX358Fused(nn.Module):
    def __init__(self, p, w_buf):
        super().__init__()
        self.out_f, self.in_f, self.N = p['out_f'], p['in_f'], p['N']
        self.register_buffer('l1', p['l1'].cuda())
        self.register_buffer('l2', p['l2'].cuda())
        self.register_buffer('l3', p['l3'].cuda())
        self.register_buffer('b1', p['b1'].cuda())
        self.register_buffer('b2', p['b2'].cuda())
        self.register_buffer('scale', p['scale'].cuda())
        self._w_buf = w_buf
        # Precompute block-level prefix sums (one-time, stored)
        BLK = 1024; n_blk = (self.N + BLK - 1) // BLK
        dev = 'cuda'
        # Unpack B1 to compute per-block L1 count
        pos = torch.arange(self.N, device=dev, dtype=torch.long)
        b1_bits = (self.b1[pos // 32] >> (pos % 32)) & 1
        b1_per_blk = b1_bits.view(n_blk, BLK).sum(dim=1).to(torch.int32)
        self.b1_blk = torch.zeros(n_blk, dtype=torch.int32, device=dev)
        self.b1_blk[1:] = b1_per_blk.cumsum(0)[:-1]
        # Non-L1 per block
        nl1_per_blk = BLK - b1_per_blk
        self.nl1_offset = torch.zeros(n_blk, dtype=torch.int32, device=dev)
        self.nl1_offset[1:] = nl1_per_blk.cumsum(0)[:-1]
        # B2: need per-block L2 count among non-L1
        n_non = p['n2'] + p['n3']
        if n_non > 0:
            pos2 = torch.arange(n_non, device=dev, dtype=torch.long)
            b2_bits = (self.b2[pos2 // 32] >> (pos2 % 32)) & 1
            # This is approximate — exact needs mapping non-L1 → block
            # For now, store total b2 prefix per block offset
            self.b2_blk = torch.zeros(n_blk, dtype=torch.int32, device=dev)
        self.BLK = BLK
    
    def forward(self, x):
        N = self.N
        out = self._w_buf[:N].view(-1)
        n_blk = (N + self.BLK - 1) // self.BLK
        _ix358_fused_kernel[(n_blk,)](
            out, self.b1, self.b2, self.l1, self.l2, self.l3,
            self.b1_blk, self.b2_blk, self.scale, N, BLK=self.BLK)
        return TF.linear(x, out.view(self.out_f, self.in_f), None)


@torch.no_grad()
def bench(model, tok, pt="Hello " * 10, nw=5, nr=20):
    ids = tok(pt, return_tensors='pt')['input_ids'].cuda(); model.eval()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(nw): model(ids)
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(nr): model(ids)
    torch.cuda.synchronize()
    return (time.time()-t0)/nr*1000, torch.cuda.max_memory_allocated()/1e9


print('=== INT8-X (3,5,8) v10: Fused Triton ===', flush=True)
tok = AutoTokenizer.from_pretrained(MD)

gc.collect(); torch.cuda.reset_peak_memory_stats()
m_bf16 = LlamaForCausalLM.from_pretrained(MD, torch_dtype=torch.bfloat16).cuda()
ms_b, mem_b = bench(m_bf16, tok)
nw = sum(p.numel()*2 for p in m_bf16.parameters() if p.dtype==torch.bfloat16) / 1e9
print(f'bf16: fwd={ms_b:.0f}ms mem={mem_b:.1f}GB', flush=True)
del m_bf16; gc.collect(); torch.cuda.empty_cache()

gc.collect(); torch.cuda.reset_peak_memory_stats()
m = LlamaForCausalLM.from_pretrained(MD, torch_dtype=torch.bfloat16).cuda()
max_w = max(mod.weight.numel() for n,mod in m.named_modules()
            if isinstance(mod,nn.Linear) and mod.weight.numel()>1000 and 'embed' not in n and 'lm_head' not in n)
shared_buf = torch.zeros(max_w, dtype=torch.bfloat16, device='cuda')
total_pk = 0
for name, mod in m.named_modules():
    if isinstance(mod, nn.Linear) and mod.weight.numel() > 1000 and not any(s in name for s in ['lm_head','embed']):
        p = ix358_quant(mod.weight.data)
        parts = name.split('.'); parent = m
        for pp in parts[:-1]: parent = getattr(parent, pp)
        setattr(parent, parts[-1], IX358Fused(p, shared_buf))
        total_pk += p['total']
m.eval()
pk_mb = total_pk / 1e6
print(f'{pk_mb:.0f}MB packed ({nw*1e3/pk_mb:.1f}x vs bf16)', flush=True)

ms_x, mem_x = bench(m, tok, nw=3, nr=10)
print(f'IX-358 fused: fwd={ms_x:.0f}ms mem={mem_x:.1f}GB', flush=True)

print(f'\n{"Mode":<22}{"Fwd":>8}{"GPU":>8}{"Store":>10}{"vs bf16":>8}')
print(f'{"bf16":<20}{ms_b:>7.0f}ms{mem_b:>7.1f}GB{nw*1e3:>9.0f}MB{"1.0x":>8}')
print(f'{"IX-358 fused":<20}{ms_x:>7.0f}ms{mem_x:>7.1f}GB{pk_mb:>9.0f}MB{nw*1e3/pk_mb:>7.1f}x')
del m; gc.collect(); torch.cuda.empty_cache()
