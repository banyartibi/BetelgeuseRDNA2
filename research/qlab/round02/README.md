# Reproducing Q-Lab Round 02

See [the report](../ROUND02.md). Run from this directory on x86-64 Linux. Assumes Python with NumPy (tested 2.5.3), local gguf-py, ccache, GCC, zstd, CBLAS headers and preferably an optimized BLAS. `build.sh` uses the NumPy wheel's ILP64 OpenBLAS if available, otherwise system CBLAS. No CUDA or model conversion. The native text GGUF is read-only. No compressed model is saved.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export NEMO_GGUF=~/Models/NemoChonk-Nano-95B-A7B.gguf
D=$(mktemp -d)
bash build.sh "$D"
python check.py "$D/gram"
# Optional: regenerate split.json via python records.py with private N04 traces.
python transfer.py "$D" >transfer.json
python ../Q02/q02_neural.py --gguf "$NEMO_GGUF" --ids split.json --confirm --out neural.json --artifacts "$D"
python sign_screen.py >sign_screen.jsonl
python prefix.py >prefix.json
python run_gram.py "$D/gram" >gram.json
python run_gram.py "$D/gram" --shared --draws 8 9 >held.json
for m in 1 3; do python run_gram.py "$D/gram" --mode "$m" --draws 6 >"ablate$m.json"; done
python run_gram.py "$D/gram" --mode 23 --draws 6 --workers 2 >null.json
python run_gram.py "$D/gram" --mode 15 >rate.json
python run_gram.py "$D/gram" --mode 15 --shared --draws 8 9 >rate_held.json
python run_gram.py "$D/gram" --mode 15 --shared --draws 6 7 --workers 2 >rate_shared.json
python blind.py "$D" >blind.json
python summarize.py >summary.json
```

Redirect output to scratch instead when checking the tracked results. The runner checks raw Q04 sizes against `transfer.json`; the summary expects the named files here. Compare bytes, not timers. The original Q02 invocation used the private traces directly; the saved split supplies the same IDs. Split rows are draws 0..9, columns HOT/WARM/COLD. `sign_screen.py` scores illustrative prequential predictors only. Shared-prior diagnostics there do not charge the reference; the actual codec never uses that reference.

`gram GGUF mode` reads two training lists (count, then projection offsets; up then down), followed by test up/down offset pairs. Output: two table sizes then one row per projection (control bytes, total bytes, sign bytes, encode s, decode s, three fitted integer coefficients). Modes are bitmasks: 1 bias, 2 within-matrix Gram, 4 paired Gram, 8 rate optimization, 16 synthetic sign randomization. Fitting an ablation sets unused coefficients to zero, not a faster kernel. Each test must pass full byte equality. The only inputs for reconstruction are serialized group tables, record bytes and, for down, the already recovered up matrix. These in-memory records are for trusted experiments only, not a file parser or a proposed serving format.
