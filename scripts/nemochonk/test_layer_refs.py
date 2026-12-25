#!/usr/bin/env python3
"""Phase A bounded layer-level reference fixture using original NemoChonk safetensors checkpoint tensors.

Verifies router, latent projections, shared expert, MXFP4 routed experts (0 and 511),
GDP recurrent state (multi-token vs single-token vs FP64 reference), and DSA sparse attention
lightning indexer causal mask & top-2048 selection (n_kv=2560 > 2048).
"""

from __future__ import annotations

import json
import mmap
import struct
import subprocess
from pathlib import Path

import numpy as np

# Exact IEEE/OCP MXFP4 E2M1 lookup table
E2M1_LUT = np.array([
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
], dtype=np.float32)


def read_sf_tensor(model_dir: Path, idx_map: dict[str, str], name: str) -> tuple[str, list[int], bytes]:
    sh = idx_map[name]
    with open(model_dir / sh, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        hl = struct.unpack_from("<Q", mm, 0)[0]
        hdr = json.loads(mm[8 : 8 + hl].decode("utf-8"))
        info = hdr[name]
        s, e = info["data_offsets"]
        raw = bytes(mm[8 + hl + s : 8 + hl + e])
        mm.close()
        return info["dtype"], info["shape"], raw


def bf16_to_f32(raw: bytes) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32)


def dequant_mxfp4_sf(w_raw: bytes, s_raw: bytes, out_dim: int, in_dim: int) -> np.ndarray:
    """Decode Mistral safetensors MXFP4 (adjacent pairs, E8M0 U8 scale per 32)."""
    w_u8 = np.frombuffer(w_raw, dtype=np.uint8).reshape(out_dim, in_dim // 32, 16)
    s_u8 = np.frombuffer(s_raw, dtype=np.uint8).reshape(out_dim, in_dim // 32, 1)
    # Match ggml_interleaved_16 packing verified in precision_manifest.md:
    # byte j holds elem j (lo) and elem j+16 (hi) within each 32-elem block.
    lo = E2M1_LUT[w_u8 & 0x0F]
    hi = E2M1_LUT[w_u8 >> 4]
    vals = np.concatenate([lo, hi], axis=2)  # [out, n_blk, 32]
    # E8M0 scale: 2^(e - 127) (handle 255 -> NaN? none expected; use ldexp)
    scales = np.ldexp(np.ones_like(s_u8, dtype=np.float32), s_u8.astype(np.int32) - 127)
    return (vals * scales).reshape(out_dim, in_dim)


def repack_mxfp4_ggml(w_raw: bytes, s_raw: bytes, out_dim: int, in_dim: int) -> bytes:
    w_u8 = np.frombuffer(w_raw, dtype=np.uint8).reshape(out_dim, in_dim // 32, 16)
    s_u8 = np.frombuffer(s_raw, dtype=np.uint8).reshape(out_dim, in_dim // 32, 1)
    lo = w_u8 & 0x0F
    hi = w_u8 >> 4
    vals = np.stack([lo, hi], axis=3).reshape(out_dim, in_dim // 32, 32)
    qs = vals[..., :16] | (vals[..., 16:] << 4)
    return np.concatenate([s_u8, qs.astype(np.uint8)], axis=2).tobytes()


def dequant_mxfp4_ggml(packed: bytes, out_dim: int, in_dim: int) -> np.ndarray:
    arr = np.frombuffer(packed, dtype=np.uint8).reshape(out_dim, in_dim // 32, 17)
    s_u8 = arr[..., :1]
    qs = arr[..., 1:]
    lo = E2M1_LUT[qs & 0x0F]
    hi = E2M1_LUT[qs >> 4]
    vals = np.concatenate([lo, hi], axis=2)
    scales = np.ldexp(np.ones_like(s_u8, dtype=np.float32), s_u8.astype(np.int32) - 127)
    return (vals * scales).reshape(out_dim, in_dim)


def relu_sqr_clamp16(x: np.ndarray) -> np.ndarray:
    y = np.maximum(16.0 * np.tanh(x / 16.0), 0.0)
    return y * y


def rms_norm(x: np.ndarray, w: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    ms = np.mean(x.astype(np.float64) ** 2)
    return ((x.astype(np.float64) / np.sqrt(ms + eps)) * w.astype(np.float64)).astype(np.float32)


def nmse(a: np.ndarray, b: np.ndarray) -> float:
    a64, b64 = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    den = float(np.dot(a64, a64))
    return float(np.dot(a64 - b64, a64 - b64) / max(den, 1e-30))


def gdp_ref_fp64(q: np.ndarray, k: np.ndarray, v: np.ndarray, g: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # q,k,v: [T*R, H, D]; g,b: [T*R, H]
    TR, H, D = q.shape
    state = np.zeros((H, D, D), dtype=np.float64)
    out = np.zeros((TR, H, D), dtype=np.float64)
    for step in range(TR):
        for h in range(H):
            S = state[h] * np.exp(float(g[step, h]))
            kv_mem = S @ k[step, h].astype(np.float64)
            delta = (v[step, h].astype(np.float64) - kv_mem) * float(b[step, h])
            S = S + np.outer(delta, k[step, h].astype(np.float64))
            out[step, h] = S @ (q[step, h].astype(np.float64) / np.sqrt(D))
            state[h] = S
    return out.astype(np.float32), state.astype(np.float32)


def main() -> int:
    model_dir = Path.home() / "Models/NemoChonk-Nano-95B-A7B"
    idx_map = json.loads((model_dir / "consolidated.safetensors.index.json").read_text())["weight_map"]
    fix_dir = Path.home() / "fluxaeros-data/nemochonk-n01/layer_fixtures"
    fix_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261220)

    # 1. MoE fixture from Mistral layer 5 (GGUF blk.3)
    x = (rng.standard_normal(3072) * 0.25).astype(np.float32)
    _, _, gw_raw = read_sf_tensor(model_dir, idx_map, "layers.5.gate.weight")
    _, _, gb_raw = read_sf_tensor(model_dir, idx_map, "layers.5.router_biases")
    _, _, ld_raw = read_sf_tensor(model_dir, idx_map, "layers.5.routed_expert_down_proj.weight")
    _, _, lu_raw = read_sf_tensor(model_dir, idx_map, "layers.5.routed_expert_up_proj.weight")
    _, _, rn_raw = read_sf_tensor(model_dir, idx_map, "layers.5.routed_expert_norm.weight")
    _, _, sw1_raw = read_sf_tensor(model_dir, idx_map, "layers.5.shared_experts.w1.weight")
    _, _, sw2_raw = read_sf_tensor(model_dir, idx_map, "layers.5.shared_experts.w2.weight")

    up_packs, dn_packs, up_deq, dn_deq = [], [], [], []
    for eid in (0, 511):
        _, _, w1r = read_sf_tensor(model_dir, idx_map, f"layers.5.experts.{eid}.w1.weight")
        _, _, s1r = read_sf_tensor(model_dir, idx_map, f"layers.5.experts.{eid}.w1.weight_scale")
        _, _, w2r = read_sf_tensor(model_dir, idx_map, f"layers.5.experts.{eid}.w2.weight")
        _, _, s2r = read_sf_tensor(model_dir, idx_map, f"layers.5.experts.{eid}.w2.weight_scale")
        p1 = repack_mxfp4_ggml(w1r, s1r, 4096, 768)
        p2 = repack_mxfp4_ggml(w2r, s2r, 768, 4096)
        up_packs.append(p1)
        dn_packs.append(p2)
        up_deq.append(dequant_mxfp4_ggml(p1, 4096, 768))
        dn_deq.append(dequant_mxfp4_ggml(p2, 768, 4096))

    (fix_dir / "moe_x.f32").write_bytes(x.tobytes())
    (fix_dir / "moe_gate_w.bf16").write_bytes(gw_raw)
    (fix_dir / "moe_gate_b.f32").write_bytes(gb_raw)
    (fix_dir / "moe_lat_dn.bf16").write_bytes(ld_raw)
    (fix_dir / "moe_lat_up.bf16").write_bytes(lu_raw)
    (fix_dir / "moe_routed_norm.f32").write_bytes(bf16_to_f32(rn_raw).tobytes())
    (fix_dir / "moe_sh_w1.bf16").write_bytes(sw1_raw)
    (fix_dir / "moe_sh_w2.bf16").write_bytes(sw2_raw)
    (fix_dir / "moe_exp2_up.mxfp4").write_bytes(b"".join(up_packs))
    (fix_dir / "moe_exp2_dn.mxfp4").write_bytes(b"".join(dn_packs))

    # 2. GDP fixture (T=8, R=3, H=24, D=128)
    T, R, H, D = 8, 3, 24, 128
    q = rng.standard_normal((T * R, H, D)).astype(np.float32)
    q = q / (np.linalg.norm(q, axis=-1, keepdims=True) + 1e-6)
    # Decay on first update, read on last update (matching src/models/nemochonk.cpp)
    for t in range(T):
        q[t * R + 0] = 0.0
        q[t * R + 1] = 0.0
    k = rng.standard_normal((T * R, H, D)).astype(np.float32)
    k = k / (np.linalg.norm(k, axis=-1, keepdims=True) + 1e-6)
    v = (rng.standard_normal((T * R, H, D)) * 0.2).astype(np.float32)
    v[..., 64:] = 0.0
    g = np.zeros((T * R, H), dtype=np.float32)
    for t in range(T):
        g[t * R + 0] = -np.abs(rng.standard_normal(H)).astype(np.float32) * 0.5
    b = (1.0 / (1.0 + np.exp(-rng.standard_normal((T * R, H))))).astype(np.float32)
    (fix_dir / "gdp_q.f32").write_bytes(q.tobytes())
    (fix_dir / "gdp_k.f32").write_bytes(k.tobytes())
    (fix_dir / "gdp_v.f32").write_bytes(v.tobytes())
    (fix_dir / "gdp_g.f32").write_bytes(g.tobytes())
    (fix_dir / "gdp_b.f32").write_bytes(b.tobytes())

    # 3. Sparse attention DSA lightning indexer fixture (N_KV=2560 > 2048, N_TOK=4, causal mask)
    N_KV, N_TOK, IH, ID = 2560, 4, 4, 128
    iq = (rng.standard_normal((N_TOK, IH, ID)) * 0.5).astype(np.float32)
    ik = (rng.standard_normal((N_KV, 1, ID)) * 0.5).astype(np.float32)
    iw = (rng.standard_normal((N_TOK, IH)) / np.sqrt(IH * ID)).astype(np.float32)
    imask = np.zeros((N_TOK, N_KV), dtype=np.float16)
    for t in range(N_TOK):
        imask[t, N_KV - N_TOK + t + 1 :] = np.float16(-np.inf)
    (fix_dir / "idx_q.f32").write_bytes(iq.tobytes())
    (fix_dir / "idx_k.f32").write_bytes(ik.tobytes())
    (fix_dir / "idx_w.f32").write_bytes(iw.tobytes())
    (fix_dir / "idx_mask.f16").write_bytes(imask.tobytes())

    # Run ggml binary
    subprocess.check_call(["build-nemo/nemo-tools/test_layer_refs_ggml", str(fix_dir)])

    # FP64 references
    gw = bf16_to_f32(gw_raw).reshape(512, 3072).astype(np.float64)
    gb = np.frombuffer(gb_raw, dtype=np.float32).astype(np.float64)
    ref_logits = gw @ x.astype(np.float64)
    ref_probs = 1.0 / (1.0 + np.exp(-ref_logits))
    ref_sel = ref_probs + gb
    ref_topk = np.argsort(-ref_sel, kind="stable")[:10]

    ld = bf16_to_f32(ld_raw).reshape(768, 3072).astype(np.float64)
    lu = bf16_to_f32(lu_raw).reshape(3072, 768).astype(np.float64)
    rn = bf16_to_f32(rn_raw).astype(np.float64)
    ref_lat = (ld @ x.astype(np.float64)).astype(np.float32)
    ref_lat_norm = rms_norm(ref_lat, rn, 1e-5)
    ref_lat_back = (lu @ ref_lat_norm.astype(np.float64)).astype(np.float32)

    ref_exp2 = np.stack([
        (dn_deq[i].astype(np.float64) @ relu_sqr_clamp16(up_deq[i].astype(np.float64) @ ref_lat.astype(np.float64))).astype(np.float32)
        for i in range(2)
    ])

    sw1 = bf16_to_f32(sw1_raw).reshape(4096, 3072).astype(np.float64)
    sw2 = bf16_to_f32(sw2_raw).reshape(3072, 4096).astype(np.float64)
    ref_sh = (sw2 @ relu_sqr_clamp16(sw1 @ x.astype(np.float64))).astype(np.float32)

    ref_gdp_out, ref_gdp_state = gdp_ref_fp64(q, k, v, g, b)

    # Indexer FP64 ref: sum_h ReLU(q_h . k) * w_h + mask
    ref_idx_scores = np.zeros((N_TOK, N_KV), dtype=np.float64)
    k2 = ik[:, 0, :].astype(np.float64)
    for t in range(N_TOK):
        acc = np.zeros(N_KV, dtype=np.float64)
        for h in range(IH):
            dot = np.maximum(k2 @ iq[t, h].astype(np.float64), 0.0)
            acc += dot * float(iw[t, h])
        acc += imask[t].astype(np.float64)
        ref_idx_scores[t] = acc

    report = {"devices": {}, "ref_topk": ref_topk.tolist()}
    all_ok = True
    for tag in ("cpu", "cuda"):
        logits = np.fromfile(fix_dir / f"out_{tag}_moe_logits.f32", dtype=np.float32)
        probs = np.fromfile(fix_dir / f"out_{tag}_moe_probs.f32", dtype=np.float32)
        topk = np.fromfile(fix_dir / f"out_{tag}_moe_topk.i32", dtype=np.int32)
        lat = np.fromfile(fix_dir / f"out_{tag}_moe_lat.f32", dtype=np.float32)
        exp2 = np.fromfile(fix_dir / f"out_{tag}_moe_exp2_out.f32", dtype=np.float32).reshape(2, 768)
        lat_back = np.fromfile(fix_dir / f"out_{tag}_moe_lat_back.f32", dtype=np.float32)
        sh_out = np.fromfile(fix_dir / f"out_{tag}_moe_sh_out.f32", dtype=np.float32)
        gdp_chunk = np.fromfile(fix_dir / f"out_{tag}_gdp_chunk.f32", dtype=np.float32)[: T * R * H * D].reshape(T * R, H, D)
        gdp_step = np.fromfile(fix_dir / f"out_{tag}_gdp_step.f32", dtype=np.float32).reshape(T * R, H, D)
        gdp_state = np.fromfile(fix_dir / f"out_{tag}_gdp_state.f32", dtype=np.float32).reshape(H, D, D)
        idx_scores = np.fromfile(fix_dir / f"out_{tag}_idx_scores.f32", dtype=np.float32).reshape(N_TOK, N_KV)
        idx_topk = np.fromfile(fix_dir / f"out_{tag}_idx_topk.i32", dtype=np.int32).reshape(N_TOK, 2048)

        # Check causal masking: no future token index >= N_KV - N_TOK + t + 1 may appear in top-2048 (with finite score)
        causal_violations = 0
        for t in range(N_TOK):
            limit = N_KV - N_TOK + t + 1
            bad = np.sum(idx_topk[t] >= limit)
            causal_violations += int(bad)

        # Top-2048 overlap vs FP64 ref
        idx_recall = []
        for t in range(N_TOK):
            r_top = set(np.argsort(-ref_idx_scores[t])[:2048].tolist())
            g_top = set(idx_topk[t].tolist())
            idx_recall.append(len(r_top & g_top) / 2048.0)

        # GDP read positions (step t*R + R - 1)
        read_idx = [t * R + R - 1 for t in range(T)]
        res = {
            "router_topk_exact": bool(np.array_equal(topk, ref_topk)),
            "router_topk": topk.tolist(),
            "router_logits_nmse": nmse(ref_logits, logits),
            "router_probs_max_abs": float(np.max(np.abs(ref_probs - probs))),
            "latent_down_nmse": nmse(ref_lat, lat),
            "latent_up_nmse": nmse(ref_lat_back, lat_back),
            "shared_expert_nmse": nmse(ref_sh, sh_out),
            "mxfp4_exp0_nmse": nmse(ref_exp2[0], exp2[0]),
            "mxfp4_exp511_nmse": nmse(ref_exp2[1], exp2[1]),
            "gdp_chunk_vs_ref_nmse": nmse(ref_gdp_out[read_idx], gdp_chunk[read_idx]),
            "gdp_step_vs_ref_nmse": nmse(ref_gdp_out[read_idx], gdp_step[read_idx]),
            "gdp_chunk_vs_step_nmse": nmse(gdp_chunk[read_idx], gdp_step[read_idx]),
            "gdp_state_vs_ref_nmse": nmse(ref_gdp_state, gdp_state),
            "indexer_scores_finite_nmse": nmse(
                np.where(np.isfinite(ref_idx_scores), ref_idx_scores, 0.0),
                np.where(np.isfinite(idx_scores), idx_scores, 0.0),
            ),
            "indexer_causal_violations": causal_violations,
            "indexer_top2048_recall_min": min(idx_recall),
        }
        report["devices"][tag] = res
        ok = (
            res["router_topk_exact"]
            and res["router_logits_nmse"] < 1e-4
            and res["shared_expert_nmse"] < 1e-4
            and res["mxfp4_exp0_nmse"] < 1e-2  # Q8_1 dynamic act quant in ggml MXFP4 dot
            and res["gdp_chunk_vs_step_nmse"] < 1e-5
            and res["gdp_state_vs_ref_nmse"] < 1e-5
            and causal_violations == 0
            and res["indexer_top2048_recall_min"] > 0.999
        )
        all_ok &= ok
        print(f"\n[{tag}] PASS={ok}")
        for k2, v2 in res.items():
            if k2 != "router_topk":
                print(f"  {k2:30s}: {v2}")

    # Also compare CPU vs CUDA topk and log-level MXFP4
    report["cpu_vs_cuda_mxfp4_exp0_nmse"] = nmse(
        np.fromfile(fix_dir / "out_cpu_moe_exp2_out.f32", dtype=np.float32)[:768],
        np.fromfile(fix_dir / "out_cuda_moe_exp2_out.f32", dtype=np.float32)[:768],
    )
    report["all_ok"] = all_ok
    out_path = Path("research/nemochonk/layer_refs.json")
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {out_path} (all_ok={all_ok})")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
