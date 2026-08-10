"""Exhaustive search: nested bitmap (3-level) all bit combinations."""
import sys, os, torch, math, itertools
sys.setrecursionlimit(10000); os.environ['PYTHONUTF8'] = '1'
import pandas
from transformers import LlamaForCausalLM

MD = r'F:\dg_minicpm5\hf_cache\models--openbmb--MiniCPM5-1B\snapshots\4e9de7a0778dc1c362e983e6858f0e77542cbdca'
m = LlamaForCausalLM.from_pretrained(MD, torch_dtype=torch.bfloat16).cuda()
all_i8 = []
for name, mod in m.named_modules():
    if isinstance(mod, torch.nn.Linear) and mod.weight.numel() > 1000 and 'embed' not in name and 'lm_head' not in name:
        w = mod.weight.data; s = w.abs().max().clamp(min=1e-8) / 127.0
        all_i8.append((w.float()/s).round().clamp(-127,127).to(torch.int8).reshape(-1))
i8 = torch.cat(all_i8); N = i8.numel(); abs_v = i8.abs(); del m

cum = {}
for t in range(128):
    cum[t] = (abs_v <= t).float().mean().item()

bit_to_thr = {1:0, 2:1, 3:3, 4:7, 5:15, 6:31, 7:63, 8:127}

# 2-level (single bitmap, 1 bit flag)
print('=== 2-level (1-bit bitmap) ===')
results2 = []
for b1 in range(1, 8):
    for b2 in range(b1+1, 9):
        t1 = bit_to_thr[b1]; t2 = bit_to_thr[b2]
        if t2 < 127: continue  # must cover all
        p1 = cum[t1]; p2 = 1.0 - cum[t1]
        flag = 1.0 + p2  # bitmap1(all) + bitmap2(rest)
        data = p1*b1 + p2*b2
        bpw = flag + data
        results2.append((bpw, (b1,b2), flag, data))
results2.sort()
for bpw, levels, flag, data in results2[:5]:
    print(f'  {str(levels):<10} flag={flag:.2f}b data={data:.2f}b total={bpw:.2f}b  {16/bpw:.2f}x')

# 3-level (nested bitmap)
print('\n=== 3-level (nested bitmap) ===')
results3 = []
for b1 in range(1, 7):
    for b2 in range(b1+1, 8):
        for b3 in range(b2+1, 9):
            t1 = bit_to_thr[b1]; t2 = bit_to_thr[b2]; t3 = bit_to_thr[b3]
            if t3 < 127: continue
            p1 = cum[t1]; p2 = cum[t2] - cum[t1]; p3 = 1.0 - cum[t2]
            flag = 1.0 + (1-p1) + p3  # bitmap1(N) + bitmap2(N-p1*N) + bitmap3(p3*N)
            data = p1*b1 + p2*b2 + p3*b3
            bpw = flag + data
            results3.append((bpw, (b1,b2,b3), flag, data))
results3.sort()
for bpw, levels, flag, data in results3[:10]:
    print(f'  {str(levels):<12} flag={flag:.2f}b data={data:.2f}b total={bpw:.2f}b  {16/bpw:.2f}x')

# 4-level (nested bitmap)
print('\n=== 4-level (nested bitmap) ===')
results4 = []
for b1 in range(1, 6):
    for b2 in range(b1+1, 7):
        for b3 in range(b2+1, 8):
            for b4 in range(b3+1, 9):
                t1=bit_to_thr[b1];t2=bit_to_thr[b2];t3=bit_to_thr[b3];t4=bit_to_thr[b4]
                if t4<127: continue
                p1=cum[t1];p2=cum[t2]-cum[t1];p3=cum[t3]-cum[t2];p4=1.0-cum[t3]
                flag = 1.0 + (1-p1) + (p3+p4) + p4
                data = p1*b1+p2*b2+p3*b3+p4*b4
                bpw = flag+data
                results4.append((bpw,(b1,b2,b3,b4),flag,data))
results4.sort()
for bpw, levels, flag, data in results4[:8]:
    print(f'  {str(levels):<16} flag={flag:.2f}b data={data:.2f}b total={bpw:.2f}b  {16/bpw:.2f}x')

# 5-level
print('\n=== 5-level (nested bitmap) ===')
results5 = []
for b1 in range(1,5):
    for b2 in range(b1+1,6):
        for b3 in range(b2+1,7):
            for b4 in range(b3+1,8):
                for b5 in range(b4+1,9):
                    ts=[bit_to_thr[b] for b in [b1,b2,b3,b4,b5]]
                    if ts[-1]<127: continue
                    ps=[cum[ts[0]]]
                    for i in range(1,5): ps.append(cum[ts[i]]-cum[ts[i-1]])
                    ps.append(1.0-cum[ts[-1]])
                    ps=ps[:5]  # 5 levels
                    flag = 1.0 + (1-ps[0]) + (1-ps[0]-ps[1]) + (ps[3]+ps[4]) + ps[4]
                    data = sum(p*b for p,b in zip(ps,[b1,b2,b3,b4,b5]))
                    bpw = flag+data
                    results5.append((bpw,(b1,b2,b3,b4,b5)))
results5.sort()
for bpw, levels in results5[:5]:
    print(f'  {str(levels):<20} total={bpw:.2f}b  {16/bpw:.2f}x')

print(f'\n=== Overall best ===')
all_r = [(bpw,levels,'2L') for bpw,levels,_,_ in results2[:3]]
all_r += [(bpw,levels,'3L') for bpw,levels,_,_ in results3[:5]]
all_r += [(bpw,levels,'4L') for bpw,levels,_,_ in results4[:5]]
all_r += [(bpw,levels,'5L') for bpw,levels in results5[:3]]
all_r.sort()
for bpw, levels, tag in all_r[:8]:
    print(f'  {tag} {str(levels):<20} {bpw:.2f}b  {16/bpw:.2f}x  {"<-- IMPLEMENT" if bpw<5.3 else ""}')
