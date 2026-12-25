#!/usr/bin/env python3
"""Bounded disk-backed (mmap) reader for paired NCH2 hidden states + NCT1 routing traces."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from export_trace import load_nct1

NCH2_HDR = struct.Struct("<4sIIIIII4xQ2Q")
NCH2_TOK = struct.Struct("<IIii")


class NCH2Dataset:
    def __init__(self, nch2_path: Path, nct1_path: Path, manifest_path: Path | None = None):
        self.nch2_path = Path(nch2_path).expanduser()
        self.nct1_path = Path(nct1_path).expanduser()
        with open(self.nch2_path, "rb") as f:
            raw = f.read(NCH2_HDR.size)
            magic, ver, hdr_b, dim, n_blocks, n_moe, flags, n_tokens, *_ = NCH2_HDR.unpack(raw)
            if magic != b"NCH2" or ver != 2:
                raise ValueError(f"Expected NCH2 v2, got magic={magic} ver={ver}")
            self.moe_blocks = np.frombuffer(f.read(n_moe * 2), dtype=np.uint16).copy()
        self.dim = int(dim)
        self.n_blocks = int(n_blocks)
        self.n_moe = int(n_moe)
        self.flags = int(flags)
        self.has_attn = bool(flags & 1)
        self.has_mix = bool(flags & 2)
        self.has_short = bool(flags & 4)
        self.data_offset = NCH2_HDR.size + self.n_moe * 2

        self.n_attn_rows = self.n_blocks if self.has_attn else 0
        self.n_mix_rows = self.n_blocks if self.has_mix else 0
        self.n_short_rows = self.n_moe if self.has_short else 0
        self.total_rows = self.n_attn_rows + self.n_mix_rows + self.n_short_rows
        self.rec_bytes = NCH2_TOK.size + self.total_rows * self.dim * 2

        file_bytes = self.nch2_path.stat().st_size
        self.n_tokens = (file_bytes - self.data_offset) // self.rec_bytes
        if n_tokens and n_tokens != self.n_tokens:
            self.n_tokens = min(int(n_tokens), self.n_tokens)

        dt = np.dtype([
            ("session_id", "<u4"),
            ("request_id", "<u4"),
            ("pos", "<i4"),
            ("token_id", "<i4"),
            ("rows", "<f2", (self.total_rows, self.dim)),
        ])
        self.mm = np.memmap(self.nch2_path, dtype=dt, mode="r", offset=self.data_offset, shape=(self.n_tokens,))

        # Align NCT1 decode records keyed by (request_id, pos)
        self.nct_meta, nct_arr = load_nct1(self.nct1_path)
        dec_arr = nct_arr[nct_arr["phase"] == 0]
        # Group by (request_id, pos) using layer index map
        blk_to_m = {int(b): i for i, b in enumerate(self.moe_blocks.tolist())}
        route_ids = {}
        route_scr = {}
        has_scores = "scores" in dec_arr.dtype.names
        for rec in dec_arr:
            key = (int(rec["request_id"]), int(rec["pos"]))
            m = blk_to_m.get(int(rec["layer"]))
            if m is None:
                continue
            if key not in route_ids:
                route_ids[key] = np.full((self.n_moe, 10), -1, dtype=np.int64)
                route_scr[key] = np.zeros((self.n_moe, 10), dtype=np.float32)
            route_ids[key][m] = rec["ids"].astype(np.int64)
            if has_scores:
                route_scr[key][m] = rec["scores"].astype(np.float32)

        keep_h = []
        ids_list = []
        scr_list = []
        self.req_ids = []
        self.positions = []
        self.token_ids = []
        for i in range(self.n_tokens):
            rid = int(self.mm[i]["request_id"])
            pos = int(self.mm[i]["pos"])
            key = (rid, pos)
            if key in route_ids and (route_ids[key] >= 0).all():
                keep_h.append(i)
                ids_list.append(route_ids[key])
                scr_list.append(route_scr[key])
                self.req_ids.append(rid)
                self.positions.append(pos)
                self.token_ids.append(int(self.mm[i]["token_id"]))

        self.h_idx = np.array(keep_h, dtype=np.int64)
        self.req_ids = np.array(self.req_ids, dtype=np.int32)
        self.positions = np.array(self.positions, dtype=np.int32)
        self.token_ids = np.array(self.token_ids, dtype=np.int32)
        self.ids = np.stack(ids_list, axis=0) if ids_list else np.zeros((0, self.n_moe, 10), dtype=np.int64)
        self.scores = np.stack(scr_list, axis=0) if scr_list else np.zeros((0, self.n_moe, 10), dtype=np.float32)

        # Build prev-token aligned index (-1 if first token of a request/non-contiguous pos)
        self.prev_idx = np.full(len(self.h_idx), -1, dtype=np.int64)
        for i in range(1, len(self.h_idx)):
            if self.req_ids[i] == self.req_ids[i - 1] and self.positions[i] == self.positions[i - 1] + 1:
                self.prev_idx[i] = i - 1

        self.split_of_req = {}
        self.name_of_req = {}
        if manifest_path and Path(manifest_path).exists():
            man = json.loads(Path(manifest_path).read_text())
            sessions = man.get("sessions", [])
            uniq_rids = sorted(set(int(r) for r in self.req_ids.tolist()))
            if len(uniq_rids) == len(sessions):
                for rid, s in zip(uniq_rids, sessions):
                    self.split_of_req[rid] = s["split"]
                    self.name_of_req[rid] = s["name"]
            else:
                for s in sessions:
                    self.split_of_req[int(s["request_id"])] = s["split"]
                    self.name_of_req[int(s["request_id"])] = s["name"]

    def __len__(self) -> int:
        return len(self.h_idx)

    def attn_row(self, block_idx: int) -> int:
        assert self.has_attn and 0 <= block_idx < self.n_blocks
        return block_idx

    def mix_row(self, block_idx: int) -> int:
        assert self.has_mix and 0 <= block_idx < self.n_blocks
        return self.n_attn_rows + block_idx

    def short_row(self, moe_idx: int) -> int:
        assert self.has_short and 0 <= moe_idx < self.n_moe
        return self.n_attn_rows + self.n_mix_rows + moe_idx

    def split_indices(self, split: str) -> np.ndarray:
        return np.array([i for i, rid in enumerate(self.req_ids) if self.split_of_req.get(int(rid)) == split], dtype=np.int64)

    def read_rows(self, sample_indices: np.ndarray, row_indices: list[int] | np.ndarray) -> np.ndarray:
        """Read selected [M, len(row_indices), dim] float32 array from mmap without loading whole file."""
        h = self.h_idx[sample_indices]
        out = np.empty((len(h), len(row_indices), self.dim), dtype=np.float32)
        for j, ri in enumerate(row_indices):
            out[:, j, :] = self.mm["rows"][h, ri, :].astype(np.float32)
        return out

    def read_single_row(self, sample_indices: np.ndarray, row_idx: int) -> np.ndarray:
        """Read [M, dim] float32 array."""
        h = self.h_idx[sample_indices]
        return self.mm["rows"][h, row_idx, :].astype(np.float32)
