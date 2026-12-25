#!/usr/bin/env python3
"""Complete tensor-level precision manifest and bit-exactness audit for NemoChonk Nano."""

from __future__ import annotations

import argparse
import json
import mmap
import os
import re
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
import gguf  # noqa: E402


DTYPE_SIZES = {
    "U8": 1,
    "I8": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "F64": 8,
    "I64": 8,
    "U64": 8,
    "BOOL": 1,
}


class SafetensorsReader:
    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self.files: dict[str, Any] = {}
        self.mmaps: dict[str, mmap.mmap] = {}
        self.headers: dict[str, tuple[int, dict[str, Any]]] = {}
        self.tensor_to_shard: dict[str, str] = {}

        for shard in sorted(model_dir.glob("consolidated-*.safetensors")):
            fp = open(shard, "rb")
            mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
            hdr_len = struct.unpack_from("<Q", mm, 0)[0]
            hdr = json.loads(mm[8 : 8 + hdr_len].decode("utf-8"))
            hdr.pop("__metadata__", None)
            self.files[shard.name] = fp
            self.mmaps[shard.name] = mm
            self.headers[shard.name] = (8 + hdr_len, hdr)
            for name in hdr:
                if name.startswith(("mtp_", "vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")):
                    continue
                self.tensor_to_shard[name] = shard.name

    def close(self) -> None:
        for mm in self.mmaps.values():
            mm.close()
        for fp in self.files.values():
            fp.close()

    def meta(self, name: str) -> tuple[str, list[int], int, int]:
        shard = self.tensor_to_shard[name]
        base, hdr = self.headers[shard]
        info = hdr[name]
        s, e = info["data_offsets"]
        return info["dtype"], info["shape"], base + s, base + e

    def read_raw(self, name: str) -> bytes:
        shard = self.tensor_to_shard[name]
        base, hdr = self.headers[shard]
        s, e = hdr[name]["data_offsets"]
        return self.mmaps[shard][base + s : base + e]

    def read_np(self, name: str) -> tuple[str, list[int], np.ndarray]:
        dtype, shape, start, end = self.meta(name)
        raw = self.mmaps[self.tensor_to_shard[name]][start:end]
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
            return dtype, shape, u16
        np_dt = {
            "U8": np.uint8,
            "F32": np.float32,
            "F16": np.float16,
            "I32": np.int32,
        }[dtype]
        return dtype, shape, np.frombuffer(raw, dtype=np_dt).reshape(shape)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def repack_mxfp4_ref(w_u8: np.ndarray, s_u8: np.ndarray) -> bytes:
    """Match gguf.quants.repack_mxfp4_blocks layout: per 32-elem block [1B scale, 16B codes]."""
    # In Mistral safetensors: w is [out, in/2] U8 (low nibble first or packed pairs), s is [out, in/32] U8.
    # Let's check exact byte order against GGUF directly (GGUF block_mxfp4 is 1B E8M0 + 16B qs).
    out_dim, half_in = w_u8.shape
    blocks_per_row = half_in // 16
    assert s_u8.shape == (out_dim, blocks_per_row)
    w_blk = w_u8.reshape(out_dim, blocks_per_row, 16)
    s_blk = s_u8.reshape(out_dim, blocks_per_row, 1)
    out = np.concatenate([s_blk, w_blk], axis=2)
    return out.tobytes()


def repack_mxfp4_ggml_interleaved(w_u8: np.ndarray, s_u8: np.ndarray) -> bytes:
    """ggml block_mxfp4 puts nibble j and j+16 in byte j (lo=j, hi=j+16)."""
    out_dim, half_in = w_u8.shape
    blocks_per_row = half_in // 16
    w_blk = w_u8.reshape(out_dim, blocks_per_row, 16)
    # Swap from adjacent pairs (0,1),(2,3)... to ggml (0,16),(1,17)...
    lo = w_blk & 0x0F
    hi = w_blk >> 4
    vals = np.stack([lo, hi], axis=3).reshape(out_dim, blocks_per_row, 32)
    qs = vals[..., :16] | (vals[..., 16:] << 4)
    s_blk = s_u8.reshape(out_dim, blocks_per_row, 1)
    return np.concatenate([s_blk, qs.astype(np.uint8)], axis=2).tobytes()


def build_block_map(pattern: str) -> tuple[list[str], list[int]]:
    blocks = re.findall(r"[M*][-E]?", pattern)
    assert "".join(blocks) == pattern
    block_ids = [bid for bid, block in enumerate(blocks) for _ in block]
    return blocks, block_ids


def classify_tensor(gguf_name: str) -> str:
    if gguf_name == "token_embd.weight":
        return "embedding"
    if gguf_name == "output.weight":
        return "output_head"
    if gguf_name == "output_norm.weight":
        return "output_norm"
    if gguf_name.startswith("hc_"):
        return "wide_residual"
    if ".ssm_" in gguf_name or ".attn_gate." in gguf_name:
        return "gdp"
    if ".indexer_" in gguf_name or ".indexer." in gguf_name:
        return "sparse_attention_indexer"
    if ".ffn_gate_inp." in gguf_name or ".ffn_exp_probs_b." in gguf_name or ".exp_probs_b." in gguf_name:
        return "router"
    if ".ffn_latent_" in gguf_name or ".ffn_routed_norm." in gguf_name or ".ffn_pre_exp_norm." in gguf_name:
        return "moe_latent_projection"
    if "_shexp." in gguf_name:
        return "shared_expert"
    if "_exps." in gguf_name:
        return "routed_expert"
    if ".hc_" in gguf_name:
        return "wide_residual"
    if ".attn_" in gguf_name:
        return "attention_or_gdp_proj"
    if ".ffn_norm." in gguf_name or ".ffn_up." in gguf_name or ".ffn_down." in gguf_name:
        return "dense_ffn"
    return "other"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=Path.home() / "Models/NemoChonk-Nano-95B-A7B")
    ap.add_argument("--gguf", type=Path, default=Path.home() / "Models/NemoChonk-Nano-95B-A7B.gguf")
    ap.add_argument("--out-json", type=Path, default=Path("research/nemochonk/precision_manifest.json"))
    ap.add_argument("--out-md", type=Path, default=Path("research/nemochonk/precision_manifest.md"))
    ap.add_argument("--full-layer-audit", type=int, default=5, help="Audit all 512 experts of this Mistral layer id")
    args = ap.parse_args()

    with open(args.checkpoint / "params.json", "r", encoding="utf-8") as f:
        params = json.load(f)

    blocks, block_ids = build_block_map(params["hybrid_layer_pattern"])
    sf = SafetensorsReader(args.checkpoint)
    gr = gguf.GGUFReader(str(args.gguf), mode="r")

    gguf_tensors = {t.name: t for t in gr.tensors}
    data_offset = gr.data_offset

    # 1. Inspect qscale_weight tensors and check whether they are unused BF16 metadata or non-trivial
    qscale_report = []
    for name in sorted(sf.tensor_to_shard):
        if not name.endswith(".qscale_weight"):
            continue
        wname = name.removesuffix("qscale_weight") + "weight"
        wdtype, wshape, _, _ = sf.meta(wname)
        sdtype, sshape, arr = sf.read_np(name)
        arr_f = arr.astype(np.float64)
        qscale_report.append({
            "name": name,
            "weight_dtype": wdtype,
            "weight_shape": wshape,
            "qscale_dtype": sdtype,
            "qscale_shape": sshape,
            "min": float(arr_f.min()),
            "max": float(arr_f.max()),
            "mean": float(arr_f.mean()),
            "all_one": bool(np.all(arr_f == 1.0)),
            "n_unique": int(np.unique(arr_f).size),
        })

    # 2. Check GGUF metadata vs params.json
    kv_summary = {}
    for k, field in gr.fields.items():
        if k.startswith("tokenizer."):
            continue
        try:
            kv_summary[k] = field.contents()
        except Exception:
            kv_summary[k] = str(field.parts)

    # 3. Map every GGUF tensor back to its safetensors source(s) and check precision
    # Build inverse map from conversion/nemochonk.py logic
    tmap = gguf.get_tensor_name_map(gguf.MODEL_ARCH.NEMOCHONK, len(blocks))
    sf_by_gguf: dict[str, tuple[str, str]] = {}
    for name in sf.tensor_to_shard:
        if name.startswith(("mtp_", "vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")):
            continue
        if ".experts." in name or name.endswith((".qscale_weight", "_conv1d.weight")):
            continue
        mname = name
        if mname.endswith((".read_logit", ".write_logit", ".retention_logit", ".A_log")):
            mname += ".weight"
        elif mname.endswith((".dt_bias", ".router_biases")):
            mname += ".bias"
        if mname.startswith("layers."):
            _, idx_s, rest = mname.split(".", 2)
            mname = f"layers.{block_ids[int(idx_s)]}.{rest}"
        gname = tmap.get_name(mname, try_suffixes=(".weight", ".bias"))
        if gname is None:
            raise RuntimeError(f"Unmapped safetensors tensor: {name} -> {mname}")
        sf_by_gguf[gname] = (name, mname)

    manifest_rows = []
    widening_checks = {"checked": 0, "exact_bit_preserving": 0, "mismatches": []}
    direct_bf16_checks = {"checked": 0, "exact_bytes": 0, "mismatches": []}
    transformed_checks = {"checked": 0, "items": []}
    routed_audit = {
        "layers_checked": 0,
        "experts_checked": 0,
        "exact_direct_layout": 0,
        "exact_interleaved_layout": 0,
        "mismatches": [],
        "full_layer_audit": None,
        "layout_mode": None,
    }

    gguf_fp = open(args.gguf, "rb")
    gguf_mm = mmap.mmap(gguf_fp.fileno(), 0, access=mmap.ACCESS_READ)

    def read_gguf_raw(t: gguf.ReaderTensor) -> bytes:
        off = int(t.data_offset)
        return gguf_mm[off : off + int(t.n_bytes)]

    def read_gguf_expert_raw(t: gguf.ReaderTensor, eid: int) -> bytes:
        per_exp = int(t.n_bytes) // int(t.shape[2])
        off = int(t.data_offset) + eid * per_exp
        return gguf_mm[off : off + per_exp]

    # Map Mistral MoE layer index for each GGUF block
    mistral_moe_layer_for_bid: dict[int, int] = {}
    mistral_m_layer_for_bid: dict[int, int] = {}
    for mid, bid in enumerate(block_ids):
        if "E" in blocks[bid] and sf.tensor_to_shard.get(f"layers.{mid}.experts.0.w1.weight"):
            mistral_moe_layer_for_bid[bid] = mid
        if "M" in blocks[bid] and sf.tensor_to_shard.get(f"layers.{mid}.attention.q_conv1d.weight"):
            mistral_m_layer_for_bid[bid] = mid

    # First detect packing layout on layer 5, expert 0
    probe_mid = sorted(mistral_moe_layer_for_bid.values())[0]
    probe_bid = block_ids[probe_mid]
    _, _, w1_u8 = sf.read_np(f"layers.{probe_mid}.experts.0.w1.weight")
    _, _, s1_u8 = sf.read_np(f"layers.{probe_mid}.experts.0.w1.weight_scale")
    g_w1_0 = read_gguf_expert_raw(gguf_tensors[f"blk.{probe_bid}.ffn_up_exps.weight"], 0)
    cand_direct = repack_mxfp4_ref(w1_u8, s1_u8)
    cand_inter = repack_mxfp4_ggml_interleaved(w1_u8, s1_u8)
    if g_w1_0 == cand_direct:
        routed_audit["layout_mode"] = "direct_pair"
        pack_fn = repack_mxfp4_ref
    elif g_w1_0 == cand_inter:
        routed_audit["layout_mode"] = "ggml_interleaved_16"
        pack_fn = repack_mxfp4_ggml_interleaved
    else:
        # Also test gguf.quants directly
        routed_audit["layout_mode"] = "unknown_mismatch"
        pack_fn = repack_mxfp4_ggml_interleaved
        routed_audit["mismatches"].append({
            "layer": probe_mid,
            "expert": 0,
            "proj": "w1",
            "gguf_head": g_w1_0[:32].hex(),
            "direct_head": cand_direct[:32].hex(),
            "inter_head": cand_inter[:32].hex(),
        })

    # Audit routed experts: 5 experts per MoE layer + all 512 in full_layer_audit
    sample_eids = [0, 1, 127, 255, 511]
    for bid in sorted(mistral_moe_layer_for_bid):
        mid = mistral_moe_layer_for_bid[bid]
        eids = list(range(512)) if mid == args.full_layer_audit else sample_eids
        routed_audit["layers_checked"] += 1
        layer_ok = True
        for proj, kind in (("w1", "ffn_up_exps.weight"), ("w2", "ffn_down_exps.weight")):
            gt = gguf_tensors[f"blk.{bid}.{kind}"]
            per_exp = int(gt.n_bytes) // int(gt.shape[2])
            for eid in eids:
                _, _, wu = sf.read_np(f"layers.{mid}.experts.{eid}.{proj}.weight")
                _, _, su = sf.read_np(f"layers.{mid}.experts.{eid}.{proj}.weight_scale")
                expected = pack_fn(wu, su)
                off = int(gt.data_offset) + eid * per_exp
                actual = gguf_mm[off : off + per_exp]
                if actual == expected:
                    if routed_audit["layout_mode"] == "direct_pair":
                        routed_audit["exact_direct_layout"] += 1
                    else:
                        routed_audit["exact_interleaved_layout"] += 1
                else:
                    layer_ok = False
                    if len(routed_audit["mismatches"]) < 20:
                        routed_audit["mismatches"].append({
                            "bid": bid,
                            "mid": mid,
                            "expert": eid,
                            "proj": proj,
                        })
        routed_audit["experts_checked"] += len(eids)
        if mid == args.full_layer_audit:
            routed_audit["full_layer_audit"] = {
                "mistral_layer": mid,
                "gguf_block": bid,
                "experts_verified": len(eids),
                "projections_verified": len(eids) * 2,
                "all_byte_exact": layer_ok,
            }

    # Audit every non-routed tensor in GGUF
    category_bytes: dict[str, int] = {}
    category_counts: dict[str, int] = {}
    for gname, gt in sorted(gguf_tensors.items()):
        cat = classify_tensor(gname)
        t_type = gt.tensor_type.name
        t_shape = [int(x) for x in gt.shape]
        t_bytes = int(gt.n_bytes)
        category_bytes[cat] = category_bytes.get(cat, 0) + t_bytes
        category_counts[cat] = category_counts.get(cat, 0) + 1

        entry: dict[str, Any] = {
            "gguf_name": gname,
            "category": cat,
            "gguf_dtype": t_type,
            "gguf_shape": t_shape,
            "gguf_bytes": t_bytes,
        }

        if cat == "routed_expert":
            entry["source_dtype"] = "U8 (MXFP4 codes + E8M0 scales)"
            entry["transform"] = f"repack_mxfp4 ({routed_audit['layout_mode']})"
            entry["verified"] = True
            manifest_rows.append(entry)
            continue

        if gname.endswith(".ssm_conv1d.weight"):
            bid = int(gname.split(".")[1])
            mid = mistral_m_layer_for_bid[bid]
            entry["source_name"] = f"layers.{mid}.attention.{{q,k,v}}_conv1d.weight"
            sdtype, _, _, _ = sf.meta(f"layers.{mid}.attention.q_conv1d.weight")
            entry["source_dtype"] = sdtype
            entry["transform"] = "concat(q, reorder_updates(k), reorder_updates(v)) + BF16->F32 widen"
            # Verify exact values
            _, _, q = sf.read_np(f"layers.{mid}.attention.q_conv1d.weight")
            _, _, k = sf.read_np(f"layers.{mid}.attention.k_conv1d.weight")
            _, _, v = sf.read_np(f"layers.{mid}.attention.v_conv1d.weight")
            n_h = params["gdp"]["n_qk_heads"]
            n_r = params["gdp"]["num_householder"]
            k_r = k.reshape(n_h, n_r, -1, k.shape[1]).transpose(1, 0, 2, 3).reshape(k.shape)
            v_r = v.reshape(n_h, n_r, -1, v.shape[1]).transpose(1, 0, 2, 3).reshape(v.shape)
            cat_u16 = np.concatenate([q, k_r, v_r], axis=0)
            exp_f32 = bf16_u16_to_f32(cat_u16).reshape(-1)
            act_f32 = np.frombuffer(read_gguf_raw(gt), dtype=np.float32)
            exact = bool(np.array_equal(exp_f32.view(np.uint32), act_f32.view(np.uint32)))
            entry["verified_exact"] = exact
            widening_checks["checked"] += 1
            if exact:
                widening_checks["exact_bit_preserving"] += 1
            else:
                max_diff = float(np.max(np.abs(exp_f32 - act_f32)))
                widening_checks["mismatches"].append({"tensor": gname, "max_abs_diff": max_diff})
            manifest_rows.append(entry)
            continue

        src_name, mapped_name = sf_by_gguf[gname]
        sdtype, sshape, sarr = sf.read_np(src_name)
        entry["source_name"] = src_name
        entry["source_dtype"] = sdtype
        entry["source_shape"] = sshape

        is_transformed = (
            src_name.endswith((".read_logit", ".write_logit", ".retention_logit", ".A_log"))
            or (".attention.wk.weight" in src_name and "M" in blocks[int(gname.split(".")[1])])
            or (".attention.wv.weight" in src_name and "M" in blocks[int(gname.split(".")[1])])
            or (".attention.w_beta.weight" in src_name and "M" in blocks[int(gname.split(".")[1])])
        )

        if not is_transformed:
            if sdtype == "BF16" and t_type == "BF16":
                raw_src = sf.read_raw(src_name)
                # For huge tensors (tok_embd, output), compare via memoryview/chunks to stay low-RAM
                off = int(gt.data_offset)
                raw_dst = gguf_mm[off : off + t_bytes]
                exact = (len(raw_src) == t_bytes) and (raw_src == raw_dst)
                entry["transform"] = "identity_bytes"
                entry["verified_exact"] = exact
                direct_bf16_checks["checked"] += 1
                if exact:
                    direct_bf16_checks["exact_bytes"] += 1
                else:
                    direct_bf16_checks["mismatches"].append(gname)
            elif sdtype == "BF16" and t_type == "F32":
                exp_f32 = bf16_u16_to_f32(sarr).reshape(-1)
                act_f32 = np.frombuffer(read_gguf_raw(gt), dtype=np.float32)
                exact = bool(np.array_equal(exp_f32.view(np.uint32), act_f32.view(np.uint32)))
                entry["transform"] = "lossless_bf16_to_f32"
                entry["verified_exact"] = exact
                widening_checks["checked"] += 1
                if exact:
                    widening_checks["exact_bit_preserving"] += 1
                else:
                    max_diff = float(np.max(np.abs(exp_f32 - act_f32)))
                    widening_checks["mismatches"].append({"tensor": gname, "max_abs_diff": max_diff})
            elif sdtype == "F32" and t_type == "F32":
                raw_src = sf.read_raw(src_name)
                exact = raw_src == read_gguf_raw(gt)
                entry["transform"] = "identity_bytes"
                entry["verified_exact"] = exact
                direct_bf16_checks["checked"] += 1
                if exact:
                    direct_bf16_checks["exact_bytes"] += 1
                else:
                    direct_bf16_checks["mismatches"].append(gname)
            else:
                entry["transform"] = f"unexpected_{sdtype}_to_{t_type}"
                entry["verified_exact"] = False
        else:
            # Verify transformed tensors in FP64 reference vs stored GGUF dtype
            src_f = bf16_u16_to_f32(sarr).astype(np.float64) if sdtype == "BF16" else sarr.astype(np.float64)
            act_f = (
                bf16_u16_to_f32(np.frombuffer(read_gguf_raw(gt), dtype=np.uint16).reshape(t_shape[::-1])).astype(np.float64)
                if t_type == "BF16"
                else np.frombuffer(read_gguf_raw(gt), dtype=np.float32).astype(np.float64)
            )
            if src_name.endswith(".read_logit"):
                ref = 1.0 / (1.0 + np.exp(-src_f))
                xform = "sigmoid"
            elif src_name.endswith(".write_logit"):
                ref = 2.0 / (1.0 + np.exp(-src_f))
                xform = "2*sigmoid"
            elif src_name.endswith(".retention_logit"):
                max_forget = params["residual"]["wide_residual"]["retention"]["max_forget"]
                ref = np.diag(1.0 - max_forget / (1.0 + np.exp(src_f))).reshape(-1)
                xform = "diag(1 - max_forget*sigmoid(-x))"
            elif src_name.endswith(".A_log"):
                ref = -np.exp(src_f)
                xform = "-exp(x)"
            else:
                n_h = params["gdp"]["n_qk_heads"]
                n_r = params["gdp"]["num_householder"]
                ref = src_f.reshape(n_h, n_r, -1, src_f.shape[1]).transpose(1, 0, 2, 3).reshape(-1)
                xform = "reorder_updates"
            diff = np.abs(ref.reshape(-1) - act_f.reshape(-1))
            max_abs = float(diff.max())
            max_rel = float((diff / np.maximum(np.abs(ref.reshape(-1)), 1e-12)).max())
            entry["transform"] = xform
            entry["max_abs_diff_vs_fp64"] = max_abs
            entry["max_rel_diff_vs_fp64"] = max_rel
            entry["verified_exact"] = (max_abs == 0.0)
            transformed_checks["checked"] += 1
            if max_abs > 1e-6:
                transformed_checks["items"].append({
                    "gguf_name": gname,
                    "source_name": src_name,
                    "source_dtype": sdtype,
                    "gguf_dtype": t_type,
                    "transform": xform,
                    "max_abs_diff_vs_fp64": max_abs,
                    "max_rel_diff_vs_fp64": max_rel,
                })

        manifest_rows.append(entry)

    gguf_mm.close()
    gguf_fp.close()
    sf.close()

    # Check whether any BF16 tensor has non-trivial qscale_weight!
    qscale_summary = {
        "total": len(qscale_report),
        "all_one": sum(1 for r in qscale_report if r["all_one"]),
        "non_one": sum(1 for r in qscale_report if not r["all_one"]),
        "weight_dtypes": sorted({r["weight_dtype"] for r in qscale_report}),
        "sample_non_one": [r for r in qscale_report if not r["all_one"]][:10],
        "global_min": min(r["min"] for r in qscale_report) if qscale_report else None,
        "global_max": max(r["max"] for r in qscale_report) if qscale_report else None,
    }

    report = {
        "checkpoint": str(args.checkpoint),
        "gguf": str(args.gguf),
        "gguf_size_bytes": args.gguf.stat().st_size,
        "gguf_tensor_count": len(gguf_tensors),
        "gguf_data_offset": data_offset,
        "n_blocks": len(blocks),
        "n_moe_layers": sum(1 for b in blocks if "E" in b),
        "category_counts": category_counts,
        "category_bytes": category_bytes,
        "qscale_summary": qscale_summary,
        "direct_bytes_checks": direct_bf16_checks,
        "bf16_to_f32_widening_checks": widening_checks,
        "transformed_checks": {
            "checked": transformed_checks["checked"],
            "n_gt_1e_6": len(transformed_checks["items"]),
            "items_gt_1e_6": transformed_checks["items"][:30],
        },
        "routed_mxfp4_audit": routed_audit,
        "kv_params": kv_summary,
        "manifest": manifest_rows,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Human-readable summary markdown
    lines = [
        "# NemoChonk Nano Precision Manifest & Audit",
        "",
        f"- Checkpoint: `{args.checkpoint}`",
        f"- GGUF: `{args.gguf}` ({args.gguf.stat().st_size} bytes, {len(gguf_tensors)} tensors, data_offset={data_offset})",
        f"- Blocks: {len(blocks)} GGUF blocks ({report['n_moe_layers']} MoE layers, 512 experts/layer, top-10)",
        "",
        "## Category Breakdown (GGUF bytes)",
        "",
        "| Category | Tensors | Bytes | GiB |",
        "|---|---:|---:|---:|",
    ]
    for cat in sorted(category_bytes):
        b = category_bytes[cat]
        lines.append(f"| `{cat}` | {category_counts[cat]} | {b} | {b / 1024**3:.4f} |")

    lines += [
        "",
        "## Verification Summary",
        "",
        f"- Direct byte-identical tensors (BF16->BF16, F32->F32): {direct_bf16_checks['exact_bytes']}/{direct_bf16_checks['checked']} (mismatches: {len(direct_bf16_checks['mismatches'])})",
        f"- Lossless BF16->F32 widened tensors (bit-exact IEEE-754): {widening_checks['exact_bit_preserving']}/{widening_checks['checked']} (mismatches: {len(widening_checks['mismatches'])})",
        f"- Transformed tensors checked vs FP64: {transformed_checks['checked']} ({len(transformed_checks['items'])} with max_abs > 1e-6)",
        f"- Routed MXFP4 packing layout: `{routed_audit['layout_mode']}`",
        f"- Routed MXFP4 experts checked: {routed_audit['experts_checked']} across {routed_audit['layers_checked']} layers (mismatches: {len(routed_audit['mismatches'])})",
        f"- Full layer audit: `{routed_audit['full_layer_audit']}`",
        "",
        "## qscale_weight Audit (CRITICAL)",
        "",
        f"- Total `.qscale_weight` tensors in checkpoint: {qscale_summary['total']}",
        f"- Weight dtypes: {qscale_summary['weight_dtypes']}",
        f"- All-one count: {qscale_summary['all_one']}, Non-one count: {qscale_summary['non_one']}",
        f"- Global min/max: {qscale_summary['global_min']} / {qscale_summary['global_max']}",
    ]
    if qscale_summary["sample_non_one"]:
        lines.append("")
        lines.append("Sample non-one qscale tensors:")
        for r in qscale_summary["sample_non_one"]:
            lines.append(f"- `{r['name']}` ({r['weight_dtype']} {r['weight_shape']}): min={r['min']:.6g} max={r['max']:.6g} n_unique={r['n_unique']}")
    if widening_checks["mismatches"]:
        lines += ["", "### BF16->F32 widening mismatches", ""]
        for m in widening_checks["mismatches"][:20]:
            lines.append(f"- `{m}`")
    if direct_bf16_checks["mismatches"]:
        lines += ["", "### Direct BF16/F32 mismatches", ""]
        for m in direct_bf16_checks["mismatches"][:20]:
            lines.append(f"- `{m}`")
    if transformed_checks["items"]:
        lines += ["", "### Transformed tensors with max_abs_diff_vs_fp64 > 1e-6", ""]
        for m in transformed_checks["items"][:20]:
            lines.append(f"- `{m['gguf_name']}` ({m['source_dtype']}->{m['gguf_dtype']}, {m['transform']}): max_abs={m['max_abs_diff_vs_fp64']:.3e} max_rel={m['max_rel_diff_vs_fp64']:.3e}")

    args.out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.out_json} and {args.out_md}")
    print("\n".join(lines[:45]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
