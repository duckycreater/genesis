# Genesis Stage 2 decision packet

19 December 2026 · Local development · **INCONCLUSIVE** · **G1 open**

**Do not scale the reflection model.** It can encode an exact six-state action while its continuous trajectory fails. A discrete state correction restores final accuracy in the prefix-trained models. Across seven other synthetic tasks it leads at equal inputs and estimated arithmetic work, yet loses at equal training time and on English and code. The best lead for further falsification is whether a system can learn which states to keep distinct and when to merge them, without being handed a finite output basis.

Read the [Stage 1 evidence audit](AUDIT.md), [derivations and prior art](OPERATORS.md), [current state and commands](../CURRENT_STATE.md) and [32-trial registry](../results/s2/runs.csv). Measurements below are from development runs. SD is the sample standard deviation across initialization and training data seeds, with shared development examples. There are too few independent seeds for confirmation.

## 1. Where long-horizon accuracy goes

I froze all six N checkpoints trained at length four. Each of 192 balanced public development programs was extended with uniform operations from a fresh stream (seed 962017). Endpoints share prefixes. This differs from the original independent length panels and leaves the reserved 64-step test stream untouched. The table averages seeds 19, 43 and 71. The first two columns score the final network answer after prefix training or terminal-only training. Remaining columns describe prefix training. Exact path means every answer through that point was right. Intermediate averages positions before the last. State is a cosine classifier of first-layer states against six training-only final-state centroids. All accuracy columns are percentages.

| Length | Final ± SD | Terminal ± SD | Exact path | Intermediate | State | Angle in degrees | Mean norm | Retained fraction |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 100 ± 0 | 100 ± 0 | 100 | 100 | 100 | 29.3 | 4.69 | .987 |
| 8 | 99.3 ± 0.8 | 100 ± 0 | 99.3 | 100 | 99.7 | 33.4 | 5.05 | .974 |
| 16 | 83.5 ± 18.8 | 90.5 ± 16.1 | 67.9 | 96.3 | 91.8 | 38.9 | 5.51 | .949 |
| 32 | 59.9 ± 32.4 | 76.2 ± 37.2 | 33.0 | 82.6 | 65.3 | 44.8 | 6.13 | .900 |
| 64 | 43.6 ± 33.1 | 67.5 ± 34.5 | 14.8 | 66.3 | 49.0 | 50.5 | 6.88 | .810 |
| 128 | 29.7 ± 23.5 | 47.6 ± 22.0 | 2.8 | 51.6 | 31.3 | 56.3 | 7.79 | .656 |
| 256 | 19.6 ± 4.3 | 29.3 ± 15.3 | 0 | 38.4 | 22.6 | 59.0 | 8.28 | .434 |
| 512 | 21.9 ± 0.5 | 20.5 ± 2.7 | 0 | 29.0 | 19.4 | 60.6 | 8.56 | .194 |
| 1,024 | 17.0 ± 0.8 | 15.8 ± 1.7 | 0 | 23.1 | 18.1 | 61.0 | 8.58 | .041 |

![Accuracy, angular drift and retention](../results/s2/horizon.png)

[All means](../results/s2/horizon_means.csv) · [Per-seed CSVs, operator diagnostics and per-program arrays](../results/s2/horizon2) · [Measurement code](horizon.py). The compressed arrays use the CSV column order between final and unit_scale. Terminal-only got 100% final accuracy at length 4 yet only 2.95% exact paths and 44.16% intermediate accuracy. Final supervision can hide an intermediate code that differs from the output labels.

### Diagnostics and competing explanations

For each operation g, compare its learned layer-one affine map F_g on the six centroid rows C with the exact reordering of C from the analytical table T. Report Frobenius error relative to ||C||, averaged over the appropriate operators and seeds. Identity compares F_e(C) to C, inverse compares F_inv(g)(F_g(C)) to C, and composition compares F_j(F_i(C)) to F_T(i,j)(C). This tests one concrete representation. Other latent bases or state partitions may exist.

| Training | Identity | Inverse | Composition | Exact action error | Noncommuting pair gap | Max Q orthogonality defect¹ | Mean A defect |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prefix | .418 | .538 | .641 | .444 | .911 | 8.60 × 10⁻⁷ | .961 |
| Terminal | .638 | .299 | .685 | .639 | .699 | 9.52 × 10⁻⁷ | 1.080 |

¹ Mean over seeds of the maximum block Frobenius norm of QᵀQ−I. A includes the learned scale. The gap is the relative distance between opposite orders for pairs that do not commute analytically. It tests order sensitivity, which alone cannot establish correctness.

- **Precision.** Across 10,368 endpoint decisions, pure FP32 and end-to-end FP64 each agreed with the standard FP32 model with FP64 scan accumulation. At 1,024, prefix models' mean maximum logit difference from FP64 was 0.000072. Numerical precision is a weak explanation for the observed failures.
- **Drift.** The last column averages the largest blockwise product of scales over each trajectory. It bounds retention of differences through the first layer. New writes increase the state norm even as old distinctions contract. Forcing unit scales in both frozen layers cut prefix accuracy at length eight from 99.3% to 47.0%. A training-time change could behave differently.
- **Seed variation.** At 64, seeds 19, 43, 71 scored 25.0%, 81.8%, 24.0%. Seed 43 had the smallest action error (.340 vs .491 and .503) and composition defect (.469 vs .723 and .729). Its accuracy still fell to 17.2% at 1,024. This is an association across three runs.
- **Gradients.** Mean norms of the correct final logit's derivatives with respect to first/last input embeddings were 0.95/3.43 at four, 78.84/462.30 at 64 and 2.31/384.11 at 1,024. All were finite. These are four fixed rows per seed, drawn from the first length-four label group. They reveal uneven sensitivity and do not estimate a population gradient bound.

### An intervention that separates state errors from readout errors

On 1,104 unique training programs, group the final first-layer states by answer and average them. Apply every operation to every center and map the result to its nearest center by cosine similarity. [The exported actions](../results/s2/extract/extraction.csv) contain the actual tables. The identity is state 0.

| Model | Correct cells out of 36, seeds 19 / 43 / 71 | Exact actions |
|---|---|---:|
| A | 6 / 6 / 4 | 0 of 3 |
| S | 7 / 12 / 19 | 0 of 3 |
| R | 27 / 24 / 20 | 0 of 3 |
| N prefix | 36 / 36 / 36 | 3 of 3 |
| N terminal | 0 / 35 / 1 | 0 of 3 |

All three prefix N tables satisfy 6/6 identities, 36/36 inverse checks and 216/216 compositions. This proves correct lookup for this grammar at arbitrary length. The original network fails on the same grammar. Terminal seed 43 misses one cell and scores only 49.0% at length 1,024 under lookup from identity. The other two terminal models illustrate how separable endpoints can coexist with different intermediate semantics.

I then [replaced gold grouping with each network's own final predictions](consolidate.py). Training predictions were all correct, hence the same groups. In prefix N, the first action from the actual zero vector also worked in all six cases. At every step I replaced the first mixer's state with its predicted center, leaving the residual, feed-forward, second block and output head intact. From zero, **576/576 final network answers at length 1,024 were correct**, versus 98/576 without replacement. Only **539/576** trajectories were correct at every prefix, with 96.88%, 100% and 83.85% exact paths by seed. Downstream errors remain. The terminal models under this intervention averaged 25.0% final accuracy from zero. See [intervention scores](../results/s2/consolidate/snap.csv).

With random subsets of 1, 4 or 16 training examples per predicted class, exact action recovery occurred in 0/60, 23/60 and 58/60 prefix trials. Twenty random restarts per network of cosine assignment with mean updates and majority prediction naming yielded 0/60 exact prefix tables. Non-bijective cluster names count as failures. These [resampling controls](../results/s2/consolidate/controls.csv) reuse three trained networks. The networks learned from labeled programs, and extraction assumes six answer classes. There is no evidence here of autonomous state discovery.

**Diagnosis.** Continuous action errors and loss of class separation explain a substantial part of the failure. Correcting first-layer drift is sufficient for the observed prefix endpoints. Orthogonality alone is insufficient. The correction changes the model. Insufficient training, the chosen parameterization and supervision can all affect how much structure is recoverable. The intervention does not establish the capacity limit of the full two-layer family.

## 2. Does any advantage survive a change of task?

The [registered panel](panel.json) fits one model jointly on eight [program generators](tasks.py). From random initialization, width 48, depth 2, vocabulary 96, matched feed-forward widths to within 0.15% total parameters. AdamW peak 0.001, 512 updates, 128 sequences per update including 16 per task, identical training programs and order within seed. Each input is a task tag, eight instructions and a query. Loss uses the final answer alone. Development contains 192 unique cases per task and split. Exact programs are excluded from training. Seeds 103, 211 and 307 share development cases. A 64-step pilot at seed 101 eliminated no model under the stated 15-point and 2× slowdown rule. No subsequent tuning of the panel.

**Competing mechanisms.** B01 is the baseline Transformer. S uses signed diagonal decay, N uses two damped reflections plus writes. Center uses h′ = c + Q(h−c) with a learned shared center, preserving distance to c. Map uses h′ = P(h+e₀)−e₀, with column-softmax P from twice the logits plus identity. This permits many-to-one behavior on a shifted simplex. The [implementation](candidates.py) uses independent candidates with the same residual interface, zero initial state, identity for padding and state reset before the current update. Four-dimensional matrix scans use FP64 accumulation. The [tests](test_stage2.py) include oracle comparisons, gradients, causal and step parity, masking and reset.

Structural evaluation forces adjacent operations 1 then 2, excluded from training, except in the last two special grammars described below. Chance means uniform among legal answers. [Training-majority baselines](../results/s2/chance.csv) vary with the shift.

| Task and rule | Chance % | B01 | S | N | Center | Map |
|---|---:|---:|---:|---:|---:|---:|
| S3 ordered permutation | 16.7 | 15.5 | 16.8 | 16.8 | 16.7 | 18.1 |
| C5 modular addition | 20 | 22.6 | 21.0 | 19.1 | 22.7 | 20.3 |
| Erase, overwrite or move ±1 | 25 | 84.7 | 84.2 | 98.4 | 49.5 | 91.0 |
| Branch on current register | 25 | 52.3 | 50.9 | 60.1 | 30.7 | 51.6 |
| Rewrite one of four symbols or reverse | 25 | 53.6 | 59.5 | 80.4 | 29.5 | 67.4 |
| Saturated zero count | 16.7 | 100 | 100 | 100 | 93.8 | 100 |
| Postfix ± mod 5, held-out tree then negate | 20 | 21.0 | 20.0 | 19.3 | 18.8 | 17.2 |
| Recall one of four mutable bindings, repeated query key | 25 | 70.8 | 65.8 | 85.6 | 28.5 | 73.6 |

![Seed curves on structural development tasks](../results/s2/mixed.png)

[All evaluations](../results/s2/curves.csv) · [Task means and SD](../results/s2/task_stats.csv) · [First observed 70% thresholds](../results/s2/threshold70.csv). The structural binding split forces the queried variable at the first and last rewrite. A rule that simply copies the last value scores 100%. On the ordinary split N gets 52.6% versus B01 54.7%. On rewriting, the ordinary split still favors N 71.9% to 54.7%. On structural count the training majority already gets 33.9%. S3, C5 and nesting remain near chance. No model shows broad algorithmic reasoning.

### Training data, work and time

Equal-weight mean structural accuracy excluding S3, in percent. Three common input budgets are observed. The last two columns linearly interpolate within each run's logged checkpoints at the smallest final work or time across all runs. Schedules remained indexed by step. [Matched records](../results/s2/matched.csv) include every seed and the quarter and half budgets.

| Model | 163,840 inputs | 327,680 | 655,360 ± SD | 239.63 GFLOPs ± SD | 5.066 s ± SD |
|---|---:|---:|---:|---:|---:|
| B01 | 35.8 | 54.0 | 57.86 ± 1.76 | 57.81 ± 1.75 | 57.36 ± 2.29 |
| S | 31.4 | 48.1 | 57.34 ± .87 | 57.34 ± .87 | 53.29 ± .92 |
| N | 34.1 | 55.0 | 66.12 ± 2.02 | 65.04 ± 1.63 | 34.46 ± 6.85 |
| Center | 25.0 | 32.2 | 39.06 ± 3.08 | 37.31 ± 3.55 | 25.22 ± 1.74 |
| Map | 34.9 | 53.1 | 60.14 ± .68 | 59.58 ± .57 | 38.61 ± 1.10 |

Paired N minus B01 differences are +8.26 ± 3.68 points at full inputs, +7.23 ± 3.21 at matched estimated work, and −22.90 ± 4.97 at matched time. N starts behind B01. It has no uniform sample-efficiency advantage.

- **Rewrite.** All N seeds first exceeded 70% at 491,520 input positions across all tasks, corresponding to 45,844–45,901 distinct programs and 6,144 rewrite exposures. Neither B01 nor S reached 70% through 655,360 inputs. Map reached it once, at the last checkpoint. The precise crossing is interval-censored.
- **Erase.** B01, S, Map and N each reached 70% with median 327,680 inputs. Median time was 2.64 s for B01 and 9.85 s for N. Center had no crossings.
- **Count.** B01 needed median 163,840 inputs, the others 327,680. On branch, only one N seed crossed. No S3, C5 or nesting crossing. Failed crossings are right-censored, never assigned a fabricated success time.

## 3. Can a constrained dictionary learn irreversible actions?

A separate CPU experiment supplies the finite state count, operator alphabet, initial class 0 and output basis. It trains on final labels for distinct programs of lengths 1 through 4. Single-operation examples directly reveal some transitions from the initial state. The pair (1,2) stays absent. An unrestricted square matrix per operator and a row-stochastic alternative start with identical actions. Each fit uses float64, full-batch Adam at 0.08, norm cap 1, 160 updates and cross-entropy on six times the output vector. Both have the same parameter and matrix-product counts. Softmax adds uncounted work. A four-fit pilot preceded 150 paired-grid fits. Hard inference rounds each row by argmax.

| Distinct programs per fit | 16 | 32 | 64 | 128 | 256 |
|---|---:|---:|---:|---:|---:|
| Exact stochastic actions out of 15 | 0 | 2 | 7 | 13 | 15 |
| Exact unrestricted actions out of 15 | 0 | 1 | 3 | 5 | 9 |

[Curves and timing](../results/s2/tables/curves.csv) · [Fitted matrices](../results/s2/tables/weights.npz). Exact requires every cell to agree with the analytic table. The 15 cells of this comparison are five tasks × three seeds. At 64 examples all stochastic C5 fits succeeded versus zero linear fits. Both solved erase in all three. At 128 examples stochastic S3 succeeded in 3/3. At 256 the unrestricted model still failed all S3 and rewrite certificates. Every certified table scored 100% on 512 programs per task at 8, 128 and 1,024 with the withheld pair forced inside the first eight. Certification follows from induction. At 256 the stochastic models also reached 100% on unrounded length-eight predictions. Long trajectories used rounded tables.

The constraint improves identification in this small setting. A change of parameterization changes optimizer geometry too. The task-specific input and output semantics, known tiny state spaces, short programs and dense tables prevent comparison of these sample counts with the end-to-end models. This does not solve hidden-state discovery or open-vocabulary transfer.

## 4. Why the language gap persists

Two new paired seeds, 103 and 211, used the Stage 1 train/dev sources and tokenizer. Context 64, vocabulary 8,192, width 64, depth 2, 120 updates, 153,600 input tokens per run. These are small development smoke runs with only one held-out document or file per domain. Ncap reduces both layers' recurrent scale to 0.25ρ from initialization, holding the initial weights fixed. Nloose raises the norm cap to one million. Both controls are follow-ups. Loss is nats per token, lower is better.

| Model | English ± SD | Code ± SD | Updates clipped | Current / lag 1 / lag 8 / lag 32 readout % |
|---|---:|---:|---:|---|
| B01 | 8.066 ± .026 | 8.296 ± .025 | 0% | 67.6 / 24.6 / 19.9 / 19.5 |
| A | 8.118 ± .014 | 8.300 ± .002 | 0% | 42.6 / 30.6 / 22.6 / 17.9 |
| N | 8.898 ± .019 | 8.936 ± .024 | 100% | 50.5 / 16.4 / 10.9 / 12.4 |
| Nloose | 8.899 ± .018 | 8.937 ± .025 | 0% | 49.5 / 16.6 / 10.8 / 11.3 |
| Ncap | 8.157 ± .001 | 8.363 ± .009 | 0% | 100 / 25.3 / 11.8 / 12.7 |
| Center | 8.583 ± .032 | 8.678 ± .023 | 100% | 16.4 / 10.5 / 11.8 / 11.4 |

- **Interference and retrieval.** On [frozen Stage 1 checkpoints](../results/s2/context/language.csv), 400 next-token positions per model, N averaged 8.927 with full history, 8.893 with the last eight tokens and 8.835 with the current token alone. B01 scored 8.206, 8.215 and 8.323. Reversing prior tokens left B01 near 8.206. Its context benefit could reflect token statistics. These short samples provide little evidence of order-sensitive long-range reasoning.
- **Identity and capacity.** A [ridge readout](representation.py) fit on 320 training crops decodes targets restricted to 32 frequent tokens from frozen final representations. The reported numbers average seeds and domains. [Majority baselines](../results/s2/readout/readout.csv) are 10.9%, 10.9%, 10.9%, 12.1%. Perfect current token recovery for Ncap is conditional on that restricted set. Lag eight and 32 remain weak. The covariance participation ratio, (tr Σ)² / tr(Σ²), at lag zero is 30.2 for N versus 10.9 for B01 and 5.5 for Ncap. More dispersed variance alone does not explain usable memory. Linear readout does not measure all possible nonlinear information.
- **Optimization.** Relaxing clipping changes mean loss by less than .001 in either domain. Stronger decay improves N by .741 and .574 nats, respectively, while reducing clipping. Ncap still trails A on code by .063 nats. This misses the nominal .05 margin even before a formal matched-work guardrail test. Changing decay affects both memory and training dynamics. Neither intervention identifies a unique optimization cause.
- **Binding and irreversible changes.** On [ordinary binding programs](../results/s2/binding/binding.csv), N scored 66.4% for queried writes at age ≤2, 34.5% for older writes. B01 got 63.6% and 43.0%. After incrementing the last queried value modulo four, both original and edited answers were correct on 29.3% of pairs for N and 28.6% for B01. Changing an unrelated value gave 35.1% and 36.1%. Overwrite and rewrite advantages coexist with weak retrieval of older bindings. These controlled programs are proxies for code dependencies. Actual code semantics and multi-document transfer remain unverified.

## 5. Measured RTX 4060 Laptop performance

Mixed panel means. Time covers synchronized training steps including loss and optimizer. Peak is PyTorch allocated memory through training and evaluation. Batch-one prefill uses ten positions. Decode times one new token from a fixed prefix cache. Reported latency is the mean of per-run medians, with p95 in parentheses. Throughput averages reciprocal medians. Mixer time isolates first-layer forward at training shape for seed 103. Each inference timing uses 20 warm-ups and 100 measured calls.

| Model | Parameters | Train s | Inputs/s | Peak MiB | Prefill ms | Decode ms (p95) | Tokens/s | Mixer ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B01 | 64,752 | 5.53 | 120,249 | 89.4 | 3.38 | 4.06 (5.52) | 247 | 1.07 |
| S | 64,848 | 7.11 | 92,293 | 88.0 | 2.68 | 1.65 (2.33) | 610 | .75 |
| N | 64,776 | 19.77 | 33,288 | 131.6 | 5.65 | 3.84 (5.85) | 262 | 2.52 |
| Center | 64,848 | 19.77 | 33,174 | 131.8 | 5.81 | 3.46 (4.87) | 290 | 2.28 |
| Map | 64,752 | 16.97 | 38,650 | 123.9 | 4.57 | 2.46 (3.93) | 412 | 1.85 |

On language, B01 and N averaged 95,050 and 15,888 training inputs/s, 254.8 and 362.5 MiB, 197 and 232 single-token predictions/s. A managed 60,633 training inputs/s and 552 predictions/s. Fixed-cache timing does not measure sustained generation or quality-adjusted serving. Small kernels, FP64 scans, launch overhead, other CPU diagnostics, thermals and the display can affect these laptop measurements. Hardware memory traffic and retired FLOPs were unavailable. Allocated memory is not traffic.

The [work estimator](study.py) counts dense projections at actual widths, attention pairs, scan products and tied logits, allowing two FLOPs per MAC and about three times forward arithmetic for training. It omits elementwise work including softmax, data movement, optimizer and evaluation. See [timings and hashes](../results/s2/runs.csv), [meter summaries](../results/s2/telemetry.csv) and [compute ledger](../COMPUTE_LEDGER.jsonl). Across pilot, mixed and language runs, 12,083,200 input positions, 2,867,200 supervised targets, 9,440 updates and about 11.057 trillion estimated training product FLOPs consumed 302.28 synchronized training seconds. The three wrappers spanned 384.53 s including setup, validation, saving and timing. GPU telemetry covered 383.69 s and 14.16 kJ including display activity. Replay used a separate 11.42 s. CPU table fits used 2,401,280 repeated targets, 24,640 updates and about 0.944 billion estimated training product FLOPs. The CPU horizon diagnostic failed once on broadcasting and succeeded after correction. Its first log is preserved. Resource intervals can overlap. Unmetered setup, tests and CPU/system energy prevent a complete electricity or economic total. Cloud expenditure was USD 0.

## 6. Decisions against the hypotheses

| Hypothesis | Evidence and disposition |
|---|---|
| H01 identity | Reject exact continuous identity for these strictly damped maps. All three prefix tables preserve it. |
| H02 inverse | Nonzero continuous defects. All decoded prefix inverses pass. Overwrite cannot have a global inverse. |
| H03 composition | Associative scan works. Token-product consistency fails continuously. Decoded prefix actions pass all 216 relations per seed. |
| H04 noncommuting long horizons | Reject robust raw extrapolation for N. Accept exact lookup only for certified tables on these grammars. |
| H05 unseen compositions | Supported conditionally by the table experiment and rewrite results. C5, S3 and nesting in the mixed panel remain near chance. |
| H06 autonomous reusable structure | Unresolved. Final labels suffice with supplied finite states. Clustering failed and endpoint success concealed inconsistent action. |
| H07 sample efficiency outside permutations | Limited evidence for C5, branch and rewrite identification under a supplied basis. Counting and wall-time results oppose a general advantage. |

**Disposition.** Retain B01 as comparator, A and S as efficient controls, N as a mechanistic probe and Map as a bounded alternative. Retire Center from general scaling at this budget. Prioritize a falsifiable test of state discovery using hidden states that outnumber output labels, aliased answers, and unseen update sequences. Require a fresh paired pilot and measured equal-time benefit with the language guardrail before considering promotion. No gate, novelty, scale or release claim follows from this packet.
