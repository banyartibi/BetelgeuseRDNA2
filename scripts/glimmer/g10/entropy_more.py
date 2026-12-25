import sys, os, numpy as np, zlib, time
sys.path.insert(0, os.path.join(os.getcwd(),"gguf-py")); import gguf
r=gguf.GGUFReader(os.path.expanduser("~/Models/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf"))
def H(counts):
    c=np.asarray(counts,dtype=np.float64); n=c.sum(); p=c[c>0]/n; return float(-(p*np.log2(p)).sum())
iq=[t for t in r.tensors if int(t.tensor_type)==18]
per=[]
for idx,t in enumerate(iq):
    flat=np.asarray(t.data).reshape(-1); nb=flat.size//98; b=flat.reshape(nb,98)
    g=np.bincount(b[:,2:66].ravel(),minlength=256)
    per.append((H(g), idx, str(t.name.decode() if isinstance(t.name,bytes) else t.name)))
    if idx%50==0: print(idx, per[-1], flush=True)
hs=np.array([p[0] for p in per])
print(f"per-tensor grid H: min={hs.min():.4f} mean={hs.mean():.4f} median={np.median(hs):.4f} max={hs.max():.4f}")
for p in sorted(per)[:5]: print(" low",p)
for p in sorted(per)[-5:]: print(" high",p)
# zlib tests on separated streams for 3 tensors (one ffn large, one attn_q)
for ti in [0, 8, 100]:
    t=iq[ti]; flat=np.asarray(t.data).reshape(-1); nb=flat.size//98; b=flat.reshape(nb,98)
    raw=flat.tobytes()
    grids=b[:,2:66].tobytes(); aux=b[:,66:98].tobytes(); d=b[:,:2].tobytes()
    # separated aux substreams: ls nibble packed, signcodes 7bit repacked? just raw aux zlib
    # grid transposed by position (64 streams)
    grids_T = b[:,2:66].T.copy()
    # ls stream
    aux32 = b[:,66:98].reshape(nb,8,4)
    def z(x): return len(zlib.compress(x,9))
    print(f"tensor {ti} {t.name} raw={len(raw)} zlib_raw={z(raw)} ({z(raw)*8/(nb*256):.4f}bpw) zlib_grids={z(grids)} zlib_gridsT={z(grids_T.tobytes())} zlib_aux={z(aux)} zlib_d={z(d)} total_sep={z(grids)+z(aux)+z(d)} bpw={(z(grids)+z(aux)+z(d))*8/(nb*256):.4f} total_T={(z(grids_T.tobytes())+z(aux)+z(d))*8/(nb*256):.4f}")
