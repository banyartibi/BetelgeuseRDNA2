import sys, json, os, collections, struct
sys.path.insert(0, os.path.join(os.getcwd(),"gguf-py"))
import gguf
def audit(path):
    r=gguf.GGUFReader(path)
    print(f"== {path} size={os.path.getsize(path)}")
    # metadata fields
    for f in r.fields.values():
        # skip tokenizer tokens huge? print scalar/array lengths
        try:
            vals=f.parts
            # try simple
            if f.name.startswith("tokenizer.ggml.tokens") or f.name.startswith("tokenizer.ggml.token_type") or f.name.endswith("merges"):
                print(f"  {f.name}: len={len(f.data)} type_array?")
                continue
            # attempt to get value via existing utils? brute print truncated
            # GGUFReaderField has .contents() ?
            try:
                v=f.contents()
            except Exception as e:
                v=f"<err {e}> types={[str(x)[:80] for x in f.types]} parts_len={len(vals)}"
            s=repr(v)
            if len(s)>500: s=s[:500]+"..."
            print(f"  {f.name}: {s}")
        except Exception as e:
            print(f"  {f.name}: ERR {e}")
    print(f"  tensors={len(r.tensors)}")
    bytype=collections.Counter()
    bytype_bytes=collections.Counter()
    bytype_elems=collections.Counter()
    names=[]
    for t in r.tensors:
        tn=str(t.tensor_type) if hasattr(t,'tensor_type') else str(t.tensor_type)
        # GGUFReaderTensor: name, tensor_type (GGMLQuantizationType), shape
        tt=t.tensor_type
        # name may be bytes?
        name=t.name.decode() if isinstance(t.name,bytes) else str(t.name)
        names.append(name)
        elems=1
        for d in t.shape: elems*=int(d)
        # bytes: data size? t.data size? offset?
        # file size per tensor approx via next offset sorted - use t.data.nbytes if memmap?
        try:
            nb=t.data.nbytes
        except Exception:
            nb=0
        bytype[str(tt)]+=1
        bytype_bytes[str(tt)]+=nb
        bytype_elems[str(tt)]+=elems
    for k in sorted(bytype):
        print(f"  TYPE {k}: tensors={bytype[k]} elems={bytype_elems[k]} payload_bytes={bytype_bytes[k]} bpw_payload={(bytype_bytes[k]*8/bytype_elems[k] if bytype_elems[k] else 0):.4f}")
    total_elems=sum(bytype_elems.values()); total_bytes=sum(bytype_bytes.values())
    print(f"  TOTAL elems={total_elems} payload={total_bytes} eff_bpw_filepayload={total_bytes*8/total_elems:.4f} file_bpw={os.path.getsize(path)*8/total_elems:.4f}")
    print("  first names:", names[:10])
    print("  sample shapes:")
    for t in r.tensors[:15]:
        name=t.name.decode() if isinstance(t.name,bytes) else str(t.name)
        print(f"    {name} shape={list(t.shape)} type={t.tensor_type} bytes={t.data.nbytes} offset={t.data_offset if hasattr(t,'data_offset') else '?'}")
    print("  last names:", names[-10:])
    # special tensors
    for special in ["fc.weight","token_embd.weight","output.weight"]:
        hits=[n for n in names if special in n]
        print(f"  contains {special}: {hits[:5]} count={len(hits)}")
    assistant=[n for n in names if "fc" in n or "draft" in n.lower() or "assistant" in n.lower()]
    print(f"  assistant/fc-like: {assistant[:20]}")
    return r

for p in sys.argv[1:]:
    audit(p)
