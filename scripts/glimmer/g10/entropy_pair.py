import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.getcwd(),"gguf-py")); import gguf
r=gguf.GGUFReader(os.path.expanduser("~/Models/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf"))
def H2(counts):
    c=np.asarray(counts,dtype=np.float64).ravel(); n=c.sum()
    if n==0: return 0
    p=c[c>0]/n; return float(-(p*np.log2(p)).sum())
def Hcond(counts2d):
    c=np.asarray(counts2d,dtype=np.float64); tot=c.sum(axis=1,keepdims=True)
    p=np.where(tot>0,c/np.maximum(tot,1),0)
    ent=np.where(p>0,-p*np.log2(np.maximum(p,1e-300)),0).sum(axis=1)
    return float((ent*tot[:,0]).sum()/tot.sum())
iq=[t for t in r.tensors if int(t.tensor_type)==18]
sel=iq[::12]  # 26 tensors
pair=np.zeros((256,256),dtype=np.int64)  # adjacent grids within supergroup (pos->pos+1)
pair_ls=np.zeros((16,256,256),dtype=np.int64)
d_joint=np.zeros((256,256),dtype=np.int64)
grid_by_prev=np.zeros((256,256),dtype=np.int64)
n=0
for t in sel:
    flat=np.asarray(t.data).reshape(-1); nb=flat.size//98; b=flat.reshape(nb,98)
    grids=b[:,2:66].reshape(nb,8,8)
    aux=b[:,66:98].reshape(nb,8,4)
    aux32=(aux[:,:,0].astype(np.uint32)|(aux[:,:,1].astype(np.uint32)<<8)|(aux[:,:,2].astype(np.uint32)<<16)|(aux[:,:,3].astype(np.uint32)<<24))
    ls=(aux32>>28).astype(int)
    # adjacent pairs pos p->p+1 for p=0..6 within supergroup
    g1=grids[:,:,:7].ravel().astype(int); g2=grids[:,:,1:].ravel().astype(int)
    pair+=np.bincount(g1*256+g2,minlength=65536).reshape(256,256)
    # ls-specific pair for ls=0..15 subsample? all
    for L in range(16):
        m=(ls==L)
        if m.any():
            gg=grids[m]  # (count,8)
            pair_ls[L]+=np.bincount((gg[:,:7].astype(int)*256+gg[:,1:].astype(int)).ravel(),minlength=65536).reshape(256,256)
    d_joint+=np.bincount(b[:,1].astype(int)*256+b[:,0].astype(int),minlength=65536).reshape(256,256)
    n+=nb
print("blocks sampled",n)
print(f"H(grid)={Hcond(pair.sum(axis=1,keepdims=True).reshape(256,1) if False else pair.sum(axis=1)[None,:]):.4f}")
# marginal of g1
print(f"H(g_next|g_prev)={Hcond(pair):.4f} -> bpw_grid={Hcond(pair)*64/256:.4f} (vs marginal)")
# H(g_next | g_prev, ls) combined: pair_ls reshaped (16*256,256)
print(f"H(g_next|g_prev,ls)={Hcond(pair_ls.reshape(4096,256)):.4f} -> bpw={Hcond(pair_ls.reshape(4096,256))*64/256:.4f}")
print(f"H(d joint hi,lo)={H2(d_joint):.4f} bits/block -> bpw={H2(d_joint)/256:.4f}")
print(f"H(dhi)={Hcond(d_joint.sum(axis=1)[None,:]):.4f} H(dlo|dhi)={Hcond(d_joint.T):.4f}")
# ls15 spike analysis: fraction
