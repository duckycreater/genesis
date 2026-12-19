# Stage 1 evidence audit

19 December 2026 · Starting branch `research/stage1` · clean revision `92ae6c7`

**The final development metrics reproduce from all 44 completed local checkpoints.** This is an evaluation replay using the same implementation on the same laptop. It establishes numerical agreement with the logs. Independent training replication and an independent gate review remain outstanding.

## Chain of evidence

[Replay code](replay.py) checked all 45 [registry entries](../EXPERIMENT_REGISTRY.jsonl). One Windows integer dtype failure had zero steps, no trained model and no score. It stays in the denominator of attempts. For each completion I checked the raw JSON hash, saved revision's resolved task configuration, manifest digest, curve checkpoints, length of the step log, checkpoint hash, model loading, optimizer state count and step numbers, dataset regeneration, exposure totals and final log metrics. The [per-seed replay](../results/s2/replay/replay.csv) includes losses, accuracy, steps, counts, clipping and product estimates. Maximum absolute differences across final development metrics were **0 nats and 0 accuracy**. Intermediate training trajectories have recorded values only. [Stage 1 tests](../results/tests-final.txt) and [current tests](../results/s2/checks-with-snap.txt) cover the implementations. The failed FP32 gradient audit preceded the switch to FP64 accumulation in R and N.

| Panel | Runs | Train length × batch × steps | Supervision | Dev lengths and sample count per length |
|---|---:|---|---|---|
| State | 15 | 8 × 128 × 300 | Last | 8, 16, 32 with 768 each |
| Short | 15 | 4 × 128 × 400 | Every prefix | 4, 8, 16 with 192 each |
| Terminal | 3 | 4 × 128 × 400 | Last | Same as short |
| Extended | 6 | 4 × 128 × 800 | Every prefix | Same as short |
| Language | 5 | 64 × 20 × 120 | Every next token | 40 windows per domain at 64 |

Symbolic seeds were 19, 43 and 71. Language used 19 alone. The combined 17,100 updates consumed 11,520,000 input positions and 7,027,200 targets. A long context and a prefix loss change the number of labels per sequence. The [protocol](../protocol.json) and [step summaries](../results/metrics.csv) separate these conditions.

| Model | State active / total | Language active / total | Short training GFLOPs per run, approximate |
|---|---:|---:|---:|
| Causal Transformer B01 | 107,840 / 107,840 | 631,104 / 631,104 | 132.91 |
| Positive A | 99,776 / 99,776 | 623,040 / 623,040 | 122.60 |
| Signed S | 99,776 / 99,776 | 623,040 / 623,040 | 122.60 |
| Scaled planar R | 99,776 / 99,776 | 623,040 / 623,040 | 123.55 |
| Two reflections N | 109,920 / 109,920 | 633,184 / 633,184 | 141.72 |

Active means structurally used dense trainable weights per forward pass. The embedding is tied to a dense output projection and counted once. No expert routing. Individual gradients can be zero. Recalculation with [report.matmul](../report.py) gives 9.691512 trillion training product FLOPs, consistent with the registry. Estimates assign a multiply-add two FLOPs and approximate backward work. They omit optimizer, pointwise, allocation and validation costs. Intermediate scan products may be overcounted. The recorded GPU power logs pass their hashes. See the [timing ledger](../GPU_LEDGER.jsonl) for boundaries.

## Fairness, leakage and uncertainty

- All models had two width-64 layers, RMSNorm, a SwiGLU feed-forward path, residuals and a tied head. B01 used four heads with RoPE and causal scaled dot-product attention. Same AdamW schedule within a panel, warm-up over 5%, cosine decay, peak learning rate 0.001 for state and 0.0003 for language, global norm cap 1. No equal tuning sweep. The same hyperparameters clipped 100% of R/N language updates versus 0% for B01 and 0.83% for A/S. Throughput, clipping, parameter count and sample order all matter. B01 is a competent small control with limited training. No evidence establishes a tuned frontier.
- The S3 generator samples six permutations uniformly. Final labels agree with a separate permutation oracle. The fixed development sets balance all six answers. Uniform valid-state chance is 16.67%, full 16-way uniform chance 6.25%. At length four there are only 1,296 programs. Holding out 192 leaves **1,104 distinct** sequences. Every short run sees all of them within 51,200 draws. Shorter prefixes recur. The harder state panel averages 37,966 distinct rows in 38,400 draws. Full train/dev input collisions were zero in every replay. The repeated programs, common development set and adaptive choice of an easier follow-up preclude a fresh generalization claim.
- [Source manifest](../DATA_MANIFEST.json) and cached source and token hashes agree, including hashes alone for the locked evaluation data. Tokenizer fit used training text and code. Crops were paired by seed, 17 English and 3 code windows per update. There were 2,384 distinct training windows among 2,400 draws. Document/repository separation and the earlier normalized 16-word check help with leakage. Short idioms and near duplicates remain possible. No locked test scoring.
- At state length 16, N averaged 16.41% and B01 17.01%. On short length 16, N scored 83.85%, 100%, 68.23% for a mean of 84.03% and sample SD 15.89 points. At similar elapsed training time, doubled-step S reached 22.92% and B01 19.79%. N terminal-only reached 91.49%. Full per-seed results and the one-seed language limits appear in the [historical ledger](../RESEARCH_LEDGER.md). Even three wins in three independent non-tied pairs give a two-sided exact sign-test p of 0.25. These are screening results.
- The construction favors orthogonal structure. A permutation matrix P permutes coordinates isometrically. The lift diag(P, det P) lies in SO(4) and respects multiplication. A transposition in that lift flips a two-plane, and a 3-cycle rotates a two-plane. Each can be represented by two reflections. This establishes compatibility in principle with an undamped block, given a suitable initial point. A zero start, affine writes and damping alter that construction. Irreversible updates cannot be represented by an invertible action on distinct states without some extra mechanism.

## Genesis section 97 remains unresolved

The [independent reconstruction](../results/audit.csv) matched 10 of 24 published entries. The ridge top-1 was 34.2333% versus 34.2000%. The constant length feature needs a zero-variance convention. This time I tested tie ordering and feasible subsets using the existing 3,000 cases, Python 3.12.13 and NumPy 2.3.5. [Sort and RNG results](../results/s2/selector2/orders.csv) and [bounds](../results/s2/selector2/selector.json) are post-hoc diagnostics.

| Selector | Slots in boundary tie | Subsets matching all four reported metrics at five decimals |
|---|---|---|
| Ridge | 2 of 27 | 4 of 351 |
| Oracle | 9 of 23 | 46 of 817,190 |
| Width | 750 of 1,000 | Each metric individually feasible within bounds. Joint feasibility unknown |
| Random | 750 of 3,000 | 0 of 24 tested seed and generation choices |

No tested sorting convention produced all four cells for a boundary-tied selector. Finding compatible subsets explains why small differences could arise. Selecting one by matching the published answer would fit the target. The original ordering, RNG stream and archive remain unknown. The missing original Genesis and D2 archives block original-code reproduction. Keep the reconstruction and archive statuses separate.
