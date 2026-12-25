import sys, os, json, math, collections, time
sys.path.insert(0, os.path.join(os.getcwd(),"gguf-py"))
import gguf, numpy as np
path=sys.argv[1] if len(sys.argv)>1 else os.path.expanduser("~/Models/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf")
max_tensors=int(sys.argv[2]) if len(sys.argv)>2 else 1000000
r=gguf.GGUFReader(path)
def H(counts):
    c=np.asarray(counts,dtype=np.float64); n=c.sum()
    p=c[c>0]/n
    return float(-(p*np.log2(p)).sum()), int(n)
grid_counts=np.zeros(256,dtype=np.int64)
grid_first_counts=np.zeros(256,dtype=np.int64)  # position 0 within quad? grids are just index stream order
# per position in block: grid index position 0..63 histogram entropy mean?
grid_pos_counts=np.zeros((64,256),dtype=np.int64)
ls_counts=np.zeros(16,dtype=np.int64)
signcode_counts=np.zeros((4,128),dtype=np.int64)  # per l within aux32
signcode_all=np.zeros(128,dtype=np.int64)
aux_bytes_counts=np.zeros(256,dtype=np.int64)  # raw byte entropy of aux section as sanity
d_hi=np.zeros(256,dtype=np.int64); d_lo=np.zeros(256,dtype=np.int64)
d_all_counts=collections.Counter()
tensor_stats=[]
t0=time.time(); total_blocks=0; total_iq_bytes=0
n_iq=0
for ti,t in enumerate(r.tensors):
    if int(t.tensor_type)!=18: continue
    n_iq+=1
    if n_iq>max_tensors: break
    name=t.name.decode() if isinstance(t.name,bytes) else str(t.name)
    arr=np.asarray(t.data)  # memmap uint8 view?
    # arr may be shape with dtype uint8 flat
    flat=arr.reshape(-1)
    nb=flat.size//98
    assert flat.size==nb*98, (name, flat.size)
    blocks=flat.reshape(nb,98)
    grids=blocks[:,2:66]  # nb x64
    grid_counts+=np.bincount(grids.ravel(),minlength=256)
    # position counts subsample rows? do all: bincount per col expensive 64 loops; do for first tensor only later
    aux=blocks[:,66:98].reshape(nb,8,4)  # 8 supergroups, 4 bytes little-endian aux32
    aux32=aux[:,:,0].astype(np.uint32)|(aux[:,:,1].astype(np.uint32)<<8)|(aux[:,:,2].astype(np.uint32)<<16)|(aux[:,:,3].astype(np.uint32)<<24)
    ls=(aux32>>28).ravel()
    ls_counts+=np.bincount(ls,minlength=16)
    for l in range(4):
        codes=((aux32>>(7*l))&127).ravel()
        signcode_counts[l]+=np.bincount(codes,minlength=128)
        signcode_all+=np.bincount(codes,minlength=128)
    d_bytes=blocks[:,:2]
    d_hi+=np.bincount(d_bytes[:,1],minlength=256)
    d_lo+=np.bincount(d_bytes[:,0],minlength=256)
    total_blocks+=nb; total_iq_bytes+=flat.size
    if n_iq<=3 or n_iq%50==0:
        print(f"{n_iq} {name} blocks={nb} elapsed={time.time()-t0:.1f}s",flush=True)
    # per-tensor grid entropy (cheap via its own hist from grids ravel bincount already? compute)
    # skip to save time; global is main
print(json.dumps({"tensors":n_iq,"blocks":int(total_blocks),"bytes":int(total_iq_bytes),"elapsed_s":time.time()-t0}))
def report(label,counts,bits_per_symbol_scale):
    h,n=H(counts); print(f"{label}: H={h:.4f} bits/sym n={n} top={np.argsort(counts)[::-1][:8].tolist()} topcounts={sorted(counts.tolist(),reverse=True)[:8]}")
    return h
hg=report("grid(all64)",grid_counts,1)
print(" bpw_grid_raw=2.0 entropy_bpw=",hg*64/256)
hls=report("ls",ls_counts,1); print("  ls entropy bpw=",hls*8/256, "raw bpw 0.125")
hsc=report("signcode(7bit)",signcode_all,1); print("  signcode entropy: per 7bit sym, bpw=",hsc*4*7/256, "raw bpw 0.875")
for l in range(4):
    hl,_=H(signcode_counts[l]); print(f" signcode l={l} H={hl:.4f}")
hdh,_=H(d_hi); hdl,_=H(d_lo); print(f"d bytes hi H={hdh:.4f} lo H={hdl:.4f} sum_bpw={(hdh+hdl)/256:.4f} raw 0.0625")
# combined independent entropy estimate (upper bound, ignores conditioning)
est = hg*64/256 + hls*8/256 + hsc*32/256 + (hdh+hdl)/256
print(f"INDEPENDENT_SUM_BPW={est:.4f} (grid {hg*64/256:.4f} + ls {hls*8/256:.4f} + sign {hsc*32/256:.4f} + d {(hdh+hdl)/256:.4f}) raw=3.0625 saving={3.0625-est:.4f}")
# grid conditional on position within 32-group? position modulo 8 (l) etc: recompute quick for first 6 tensors
# Also pair entropy grid pairs (2 consecutive grids = 16 bits raw) sample
out={"grid_counts":grid_counts.tolist(),"ls_counts":ls_counts.tolist(),"signcode_all":signcode_all.tolist(),"d_hi":d_hi.tolist(),"d_lo":d_lo.tolist(),"blocks":int(total_blocks)}
json.dump(out,open("/tmp/opencode/iq3_entropy_counts.json","w"))
