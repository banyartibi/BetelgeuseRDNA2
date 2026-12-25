Round 02 update: [corrected and executed](../ROUND02.md#q02-and-the-alternatives-that-lost). The status below refers to Round 01 only.

# Q02 — NOT RUN (session died before execution)

The Q02 agent (neural entropy modelling: small MLPs / convolutional /
autoregressive predictors, held-out experts + held-out layers) hit the
free-usage limit before running anything. What exists:

- `research/qlab/Q02/q02_neural.py` — a complete-looking pure-numpy
  screening script (853 lines; decode order: scales first, then causal
  magnitude/sign features; N04 channel baseline with charged down-column
  classes; train layers {3,14,25,37}, held-out layers {8,19,30}).

No results, no report, no leaderboard row. The script is unexecuted and
unverified by the coordinator — do not cite any numbers from it. A future
session should run it as-is first (CPU, OMP_NUM_THREADS=1) and report
held-out cross-entropy vs N04 3.81574 frozen CE, with predictor storage
charged. This is the single largest open gap in Round 01: the only
assignment that could have found nonlinear sign/magnitude structure
beyond histograms was never executed.
