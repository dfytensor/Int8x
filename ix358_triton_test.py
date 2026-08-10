"""Test Triton kernel on 32-element known data."""
import sys,os,torch;sys.path.insert(0,r'F:\dg_minicpm5');os.environ['PYTHONUTF8']='1';sys.setrecursionlimit(10000)
import pandas
import triton,triton.language as tl

def pbs(vals,b):
    nbits=vals.numel()*b;pad=(-nbits)%32
    if pad:vals=torch.cat([vals,vals.new_zeros(pad)])
    bits=((vals.unsqueeze(-1)>>torch.arange(b))&1).to(torch.int64).reshape(-1)
    nw=(bits.numel()+31)//32
    if nw*32>bits.numel():bits=torch.cat([bits,torch.zeros(nw*32-bits.numel(),dtype=torch.int64)])
    return (bits.reshape(nw,32)<<torch.arange(32,dtype=torch.int64)).sum(-1).to(torch.int32)

@triton.jit
def _kernel(out_ptr,b1_ptr,b2_ptr,l1_ptr,l2_ptr,l3_ptr,
            b1_blk_ptr,b2_blk_ptr,scale_ptr,N:tl.constexpr,BLK:tl.constexpr):
    pid=tl.program_id(0)
    offs=pid*BLK+tl.arange(0,BLK);mask=offs<N
    b1_word=offs//32;b1_bit=offs%32
    b1_val=tl.load(b1_ptr+b1_word,mask=mask,other=0)
    is_l1_bit=((b1_val>>b1_bit)&1).to(tl.int32)
    l1_before=tl.load(b1_blk_ptr+pid)
    l1_local=tl.cumsum(is_l1_bit,axis=0)-1
    l1_rank=l1_before+l1_local
    l1_rank=tl.where(is_l1_bit==1,l1_rank,0)
    # L1: 3-bit extract (uint32 logical shift!)
    bp1=l1_rank*3;w1i=bp1//32;s1=bp1%32
    w1a=tl.load(l1_ptr+w1i,mask=mask,other=0).to(tl.uint32)
    c1=(s1+3)>32
    w1b=tl.where(c1,tl.load(l1_ptr+w1i+1,mask=mask,other=0).to(tl.uint32),tl.zeros((BLK,),tl.uint32))
    l1v=tl.where(c1,((w1a>>s1)|(w1b<<(32-s1)))&0x7,(w1a>>s1)&0x7).to(tl.int32)-3
    # Non-L1 rank
    nl1_bit=1-is_l1_bit
    nl1_before=pid*BLK-l1_before
    nl1_local=tl.cumsum(nl1_bit,axis=0)-1
    nl1_rank=nl1_before+nl1_local
    nl1_rank=tl.where(nl1_bit==1,nl1_rank,0)
    # B2
    b2w=nl1_rank//32;b2b=nl1_rank%32
    b2v=tl.load(b2_ptr+b2w,mask=mask,other=0)
    is_l2_bit=((b2v>>b2b)&1).to(tl.int32)
    is_l2_bit=tl.where(nl1_bit==1,is_l2_bit,0)  # only valid for non-L1
    b2_before=tl.load(b2_blk_ptr+pid)
    b2_local=tl.cumsum(is_l2_bit,axis=0)-1
    b2_rank=b2_before+b2_local
    b2_rank=tl.where(is_l2_bit==1,b2_rank,0)
    # L2: 5-bit (uint32 logical shift!)
    bp2=b2_rank*5;w2i=bp2//32;s2=bp2%32
    w2a=tl.load(l2_ptr+w2i,mask=mask,other=0).to(tl.uint32)
    c2=(s2+5)>32
    w2b=tl.where(c2,tl.load(l2_ptr+w2i+1,mask=mask,other=0).to(tl.uint32),tl.zeros((BLK,),tl.uint32))
    l2v=tl.where(c2,((w2a>>s2)|(w2b<<(32-s2)))&0x1F,(w2a>>s2)&0x1F).to(tl.int32)-15
    # L3: position = cumulative L3 count = cumulative (non-L1 AND non-L2) count
    is_l3_bit=tl.where(nl1_bit==1, 1-is_l2_bit, 0).to(tl.int32)
    l3_before=tl.load(b2_blk_ptr+pid)  # reuse: b2_blk = L2 count before block
    # l3 count before this block = total non-L1 before - total L2 before
    nl1_total_before=pid*BLK-l1_before
    l3_total_before=nl1_total_before-l3_before
    l3_local=tl.cumsum(is_l3_bit,axis=0)-1
    l3r=l3_total_before+l3_local
    l3r=tl.where(is_l3_bit==1,l3r,0)
    l3r_safe=tl.where(l3r<0,0,l3r)
    l3v=tl.load(l3_ptr+l3r_safe,mask=mask,other=0).to(tl.int32)-127
    # Select
    val=tl.where(is_l1_bit==1,l1v.to(tl.int32),
        tl.where(is_l2_bit==1,l2v.to(tl.int32),l3v))
    sc=tl.load(scale_ptr).to(tl.float32)
    w=(val.to(tl.float32)*sc).to(tl.bfloat16)
    tl.store(out_ptr+offs,w,mask=mask)

# Test data
i8=torch.tensor([0,1,-1,2,-2,3,-3,4,-4,5,-5,8,-8,15,-15,16,-16,20,-20,50,-50,0,1,-1,7,-7,10,-10,0,0,1,-1],dtype=torch.int8)
N=32;BLK=32;scale_val=0.01
is_l1=i8.abs()<=3;is_l2=(i8.abs()>3)&(i8.abs()<=15)
n1=is_l1.sum().item();n2=is_l2.sum().item();n3=N-n1-n2
l1_pk=pbs((i8[is_l1]+3).to(torch.int32),3)
l2_pk=pbs((i8[is_l2]+15).to(torch.int32),5)
l3_rw=(i8[i8.abs()>15]+127).to(torch.uint8)
b1_pk=pbs(is_l1.to(torch.int32),1)
b2_d=is_l2[~is_l1]
b2_pk=pbs(b2_d.to(torch.int32),1)
scale=torch.tensor(scale_val,dtype=torch.bfloat16)
b1_blk=torch.tensor([0],dtype=torch.int32)  # first block, no prior L1
b2_blk=torch.tensor([0],dtype=torch.int32)  # first block, no prior L2

# Move to GPU
l1_g=l1_pk.cuda();l2_g=l2_pk.cuda();l3_g=l3_rw.cuda()
b1_g=b1_pk.cuda();b2_g=b2_pk.cuda();scale_g=scale.cuda()
b1b_g=b1_blk.cuda();b2b_g=b2_blk.cuda()
out=torch.zeros(N,dtype=torch.bfloat16,device='cuda')

_kernel[(1,)](out,b1_g,b2_g,l1_g,l2_g,l3_g,b1b_g,b2b_g,scale_g,N,BLK=BLK)
torch.cuda.synchronize()

w_gt=i8.float()*scale_val
diff=(out.cpu()-w_gt).abs()
print(f'Max diff: {diff.max():.6f}')
print(f'Match: {(diff<0.001).float().mean()*100:.1f}%')
for i in range(N):
    d=diff[i].item()
    if d>0.001:
        print(f'  [{i}] gt={w_gt[i]:.4f} triton={out[i].item():.4f} i8={i8[i].item()} is_l1={is_l1[i].item()} is_l2={is_l2[i].item()}')
