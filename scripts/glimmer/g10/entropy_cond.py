import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.join(os.getcwd(),"gguf-py")); import gguf
path=os.path.expanduser("~/Models/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf")
r=gguf.GGUFReader(path)
def Hc(counts):
    # counts array any shape, last? We'll pass 2d [ctx][sym]
    c=counts.astype(np.float64); tot=c.sum(axis=1,keepdims=True); p=np.where(tot>0,c/np.maximum(tot,1),0)
    with np.errstate(divide='ignore',invalid='ignore'):
        ent=np.where(p>0,-p*np.log2(np.maximum(p,1e-300)),0).sum(axis=1)
    return float((ent*tot[:,0]).sum()/tot.sum())
# sample: take every 13th IQ tensor (~24 tensors across layers) plus all blk0 types? Use stride
iq=[t for t in r.tensors if int(t.tensor_type)==18]
sel=iq[::6]
print("selected",len(sel),"of",len(iq))
grid_by_ls=np.zeros((16,256),dtype=np.int64)
grid_by_ls_pos=np.zeros((16,8,256),dtype=np.int64)  # pos in supergroup 0..7 (grid index within 32 weights)
grid_all=np.zeros(256,dtype=np.int64)
ls_by_dhi=np.zeros((256,16),dtype=np.int64)
grid_pair_next=np.zeros((256,256),dtype=np.int64)  # sample only first tensor? memory ok 65k
grid_by_dhi_bucket=np.zeros((32,256),dtype=np.int64) # d high byte >>3 (29 buckets) approx exponent bucket
nblocks=0
for t in sel:
    flat=np.asarray(t.data).reshape(-1); nb=flat.size//98; blocks=flat.reshape(nb,98)
    grids=blocks[:,2:66].reshape(nb,8,8)  # 8 supergroups, 8 grids each in order as stored? qs layout: for ib32, l=0..3, pair (2l,2l+1) => within supergroup grids order [g0,g1,g2,g3,g4,g5,g6,g7] corresponding weights j and j+4 interleaving? still position matters
    aux=blocks[:,66:98].reshape(nb,8,4)
    aux32=(aux[:,:,0].astype(np.uint32)|(aux[:,:,1].astype(np.uint32)<<8)|(aux[:,:,2].astype(np.uint32)<<16)|(aux[:,:,3].astype(np.uint32)<<24))
    ls=(aux32>>28).astype(int)  # nb x8
    # grid_by_ls
    for sg in range(8):
        # use bincount on combined index ls*256+grid
        idx=(ls[:,sg:sg+1]*256+grids[:,sg,:]).ravel()
        grid_by_ls+=np.bincount(idx,minlength=16*256).reshape(16,256)
        for pos in range(8):
            idx2=((ls[:,sg]*8+pos)*256+grids[:,sg,pos])
            grid_by_ls_pos.reshape(128,256).__iadd__(np.bincount(idx2,minlength=128*256).reshape(128,256))
    grid_all+=np.bincount(grids.ravel(),minlength=256)
    dhi=blocks[:,1].astype(int)
    # ls_by_dhi: repeat dhi per sg
    idx=(np.repeat(dhi,8)*16+ls.ravel())
    ls_by_dhi+=np.bincount(idx,minlength=256*16).reshape(256,16)
    bucket=(dhi>>3)
    idx=(np.repeat(bucket*8,8).reshape(nb,8,8) if False else (bucket[:,None,None]*256+grids).ravel())
    grid_by_dhi_bucket+=np.bincount(idx,minlength=32*256).reshape(32,256)
    nblocks+=nb
    print(".",end="",flush=True)
print("\nblocks",nblocks)
print(f"H(grid)={Hc(grid_all[None,:]):.4f} bpw={Hc(grid_all[None,:])*64/256:.4f}")
hg_ls=Hc(grid_by_ls); print(f"H(grid|ls)={hg_ls:.4f} bpw={hg_ls*64/256:.4f}")
hg_lsp=Hc(grid_by_ls_pos.reshape(128,256)); print(f"H(grid|ls,pos8)={hg_lsp:.4f} bpw={hg_lsp*64/256:.4f}")
hg_db=Hc(grid_by_dhi_bucket); print(f"H(grid|dhi>>3)={hg_db:.4f} bpw={hg_db*64/256:.4f}")
# H(ls) and H(ls|dhi)
ls_tot=grid_by_ls.sum(axis=1)
print(f"H(ls)={Hc(ls_tot[None,:]):.4f} bpw={Hc(ls_tot[None,:])*8/256:.4f}")
print(f"H(ls|dhi byte)={Hc(ls_by_dhi):.4f} bpw={Hc(ls_by_dhi)*8/256:.4f}")
print("ls hist",ls_tot.tolist())
print("grid top ls0",np.argsort(grid_by_ls[0])[::-1][:10].tolist(), sorted(grid_by_ls[0].tolist(),reverse=True)[:10])
print("grid top ls15",np.argsort(grid_by_ls[15])[::-1][:10].tolist(), sorted(grid_by_ls[15].tolist(),reverse=True)[:10])
print("grid top ls7",np.argsort(grid_by_ls[7])[::-1][:10].tolist())
# joint estimate: grid|ls,pos + ls|dhi + sign 0.875 + d : d joint entropy? hi+lo independent approx from earlier 0.0368 bpw
print(f"COND_SUM_BPW approx = {hg_ls*64/256:.4f} + {Hc(ls_tot[None,:])*8/256:.4f} + 0.875 + 0.0368 = {hg_ls*64/256+Hc(ls_tot[None,:])*8/256+0.875+0.0368:.4f}")
print(f"COND_POS_SUM_BPW approx = {hg_lsp*64/256+Hc(ls_tot[None,:])*8/256+0.875+0.0368:.4f}")
