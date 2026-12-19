# Project Genesis · Stage 4 decision packet

19 December 2026 · **INCONCLUSIVE · G1 OPEN · No promotion**

The strongest transfer came from supplying the right relationship. For a query whose most recent identical token is a key, reading the value immediately following that key solved the renamed-key tests. Learning which relationship to use improved some results, but the fixed rule was more reliable on that task. Reversing the order of keys and values broke both approaches. A small rule search adapted quickly only because the correct solution was in its supplied language.

[Evidence synthesis and twelve-hypothesis screen](SCREEN.md) · [Mathematical contracts](CONTRACT.md) · [Study configuration](panel.json) · [Follow-up rationale](FOLLOWUP.md) · [Reproduction](../CURRENT_STATE.md) · [Training registry](../results/s4/report/runs.csv) · [Compute ledger](../COMPUTE_LEDGER.jsonl)

## 1. Decisions against the fifteen questions

| Question | Status | Evidence and interpretation |
|---|---|---|
| 1. New principles investigated | INCONCLUSIVE | Tested reusable finite compositions, context-dependent control on token relations, and uncertainty over predictive histories. The proposals address foundational questions. No new foundation was established. |
| 2. Biochemical origins | PASS for translation | Catalysis suggested amortized compilation. Allostery suggested small functional controls. Folding and separation suggested temporary relational groups. Pathways suggested composition. Proofreading suggested testing evidence before replacing a prediction. |
| 3. Precise mechanism | PASS for implementation | Four-symbol function composition, three causal position maps, an observed-history probability mixture and direct corruption tests have explicit [contracts](CONTRACT.md). |
| 4. Prior art | PASS for focused screen | Transformation monoids, program libraries, induction heads, conditional mixtures, predictive suffix models and quantization cover the main operations. A full priority review remains open. |
| 5. Rejections | FAIL for general adoption | Unconditional compilation, learned content routing as a general transfer solution, automatic nearest-support repair and fixed-depth certainty all have direct counterexamples. |
| 6. Measurable advantages | PASS in bounded cases | Repeated blocks amortized CPU dispatch. Exact matching enabled longer recall. A history mixture used limited observations efficiently. |
| 7. Transfer | PASS for key renaming only | Follow scored 100% with new keys. Reversing the layout or renaming values reduced it to roughly chance. No broad algorithm transfer. |
| 8. Sample efficiency | PASS for retrieval | Follow crossed 70% on both retrieval targets after 40 updates in all seeds. B01 missed both through 320. A supplied dictionary already solves these tasks. |
| 9. Wall time | PASS in selected regimes | Compiled actions saved time on recurring words, lost on new ones. Uniform had lower short-budget language losses. These effects depend on workload and hardware. |
| 10. Language and code | INCONCLUSIVE | B01 led English and A led code at equal inputs. At 1.490 seconds Uniform led both. All models crossed both loss thresholds at the same recorded update. New models failed controlled code execution prediction. |
| 11. Information | PASS for measured boundaries | Exact key identity survived with full context. Cropping, averaging incompatible writes or changing the output alphabet destroyed useful information. Uncertain histories benefited from retaining alternatives at low data. |
| 12. New failures | PASS for falsification | Valid substitutions defeated the repair detector. Frozen projections allowed indirect control learning. Changed primitive semantics made stale compiled programs incorrect. |
| 13. Foundational novelty | FAIL | N0 mechanisms and incremental N1 experimental variants only. No demonstrated interaction justifying N2 or stronger. |
| 14. G1 | INCONCLUSIVE | Section 54 remains controlling. No stable representative-scale language pilot or formal independent review. G2 onward remains BLOCKED. |
| 15. Highest-value next test | INCONCLUSIVE hypothesis | Predict previously unseen bindings from partial examples where both layout and naming change per episode, and where no eligible rule may exist. Test abstention, update cost and generalization to naturally occurring code scopes before increasing model scale. |

## 2. Neural study

B01 is a two-layer causal Transformer with RoPE, RMSNorm and SwiGLU. A is the positive diagonal state-space comparator. Hard is the Stage 3 straight-through fast-weight memory. Follow retrieves the successor of the last equal input. Uniform averages that position, the previous equal input and the immediately preceding input. Random fixes a random projection over these three paths. Route learns the projection. Role selects from three learned distributions using geometry alone. Role was a separate exploratory follow-up after the initial transfer results.

[Trainer](study.py) and [implementation](relations.py). From random initialization, paired seeds 503, 509 and 521. Two 20-step pilot panels at seed 499 covered seven initial models and one follow-up respectively. Neither stopping rule fired. No per-model tuning. Same ordered minibatches and learning-rate schedule within each panel. The strongest controls benefit from modern causal attention or established recurrence. The hyperparameters need not be optimal for any model. All scores are development evidence with shared examples. ± indicates sample SD over three seeds.

![Stage 4 learning curves](../results/s4/report/curves.png)

### English and code early in the search

The language panel ran before the main structural sweep. Width 64, context 64, tied vocabulary 8,192, 20 windows per step including 17 English, 120 steps, AdamW peak .0003. The [frozen data manifest](../DATA_MANIFEST.json) supplies a training-only tokenizer and one development document or Python file per domain. Aggregate losses are nats per next token. The first two columns use 153,600 positions per seed. Paired entries are English / code.

| Model | English ± SD | Code ± SD | 581.21 product GFLOPs | 1.490 elapsed seconds |
|---|---:|---:|---|---|
| B01 | 8.079 ± .024 | 8.290 ± .009 | 8.083 / 8.293 | 8.219 / 8.407 |
| A | 8.080 ± .008 | 8.284 ± .026 | 8.081 / 8.284 | 8.427 / 8.571 |
| Hard | 8.123 ± .011 | 8.316 ± .012 | 8.124 / 8.317 | 8.225 / 8.402 |
| Follow | 8.128 ± .026 | 8.337 ± .010 | 8.128 / 8.337 | 8.191 / 8.389 |
| Uniform | 8.113 ± .025 | 8.326 ± .007 | 8.113 / 8.327 | 8.160 / 8.365 |
| Random | 8.118 ± .026 | 8.329 ± .007 | 8.119 / 8.330 | 8.181 / 8.382 |
| Route | 8.118 ± .026 | 8.329 ± .007 | 8.118 / 8.330 | 8.219 / 8.413 |
| Role | 8.112 ± .024 | 8.326 ± .006 | 8.112 / 8.326 | 8.180 / 8.382 |

[Per-seed curves](../results/s4/report/curves.csv) · [Matched budgets](../results/s4/report/matched.csv) · [First observed crossings and misses](../results/s4/report/thresholds.csv). At 51,200 positions B01 averaged 8.504 / 8.648, Route 8.598 / 8.727 and Role 8.589 / 8.722. All models first met the predefined English 8.30 and code 8.50 targets at update 80, corresponding to 102,400 inputs. Median synchronized training seconds to this checkpoint were 1.47 for B01, 2.08 for A, 1.06 for Follow, 1.02 for Random, 1.39 for Route and 1.20 for Role. True crossings lie between measurements. A timing advantage at this coarse resolution cannot establish lower sample requirements.

**Context and executable tests.** At positions 31, 47 and 63 across the two domains, mean B01 loss rose from 8.169 to 8.282 when only the current token remained. A rose from 8.168 to 8.220. Follow stayed near 8.229 and Role stayed near 8.216. The [context records](../results/s4/transfer/context.csv) include a distant-repeat subset. The relation mechanism helps little when a useful context does not consist of an exact recurring key.

The [language probes](../results/s4/transfer/language.csv) and [Role follow-up](../results/s4/role/transfer/language.csv) use 192 balanced examples per task. They test entity-to-color consistency, in-context repetition, Python variable shadowing and modular arithmetic. Only locally generated fixed arithmetic and scope templates were executed to establish the correct output. Corpus code was read as tokens only. All new relation variants averaged exactly 25% on each four-way choice. The best comparator scored 27.4% on repetition. Full-vocabulary top-1 was zero across the four probes. This small pilot offers no evidence of code generation capability. A forced choice over four values is an easier diagnostic than executable program synthesis.

### Eight structural tasks

The [Stage 3 generator](../stage3/structural.py) supplies disjoint train and dev programs. Width 48, two layers, sequence length 16, batch 128 including 16 per family, 320 updates, peak rate .001. Per seed this is 40,960 programs and 655,360 positions. There are 256 cases per family and split. Full-input accuracy in percent follows. Only the last answer is supervised.

| Shifted task | B01 | A | Hard | Follow | Uniform | Random | Route | Role |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| First key among seven | 29.4 | 35.3 | 58.6 | 100 | 65.4 | 100 | 100 | 100 |
| Binding without a later write to the query | 30.9 | 39.5 | 64.8 | 100 | 63.9 | 100 | 100 | 100 |
| Two-edge graph traversal | 48.6 | 48.6 | 48.7 | 42.6 | 53.5 | 42.6 | 42.6 | 42.6 |
| Irreversible overwrite | 69.8 | 46.2 | 31.6 | 24.6 | 71.4 | 74.9 | 73.3 | 73.3 |
| Conditional register | 44.0 | 37.4 | 25.1 | 31.6 | 42.6 | 45.8 | 44.4 | 42.6 |
| Saturated count | 85.7 | 81.6 | 57.4 | 23.8 | 19.4 | 19.9 | 20.8 | 19.3 |
| Continuous filter, four bins | 83.9 | 78.1 | 46.0 | 12.9 | 47.3 | 50.1 | 49.3 | 46.1 |
| Unseen postfix tree | 22.9 | 23.4 | 24.6 | 23.0 | 22.5 | 23.4 | 23.2 | 22.1 |

The middle four nonrelational tasks force the ordered pair (1,2) absent from training. Uniform legal guessing is 25% except count at 16.7%. A common task tag or a repeated literal can provide shortcuts. Nesting remains near chance. The graph label requires two steps, which cannot be inferred from one successful binding alone.

| Mean of eight shifted tasks | Equal inputs ± SD | 237.06 GFLOPs | 3.499 train seconds | 3.799 elapsed seconds | Excluding recall and binding at equal inputs |
|---|---:|---:|---:|---:|---:|
| B01 | 51.89 ± .67 | 51.81 | 51.32 | 51.21 | 59.14 |
| A | 48.76 ± 1.72 | 48.67 | 41.55 | 41.55 | 52.56 |
| Hard | 44.61 ± 1.94 | 44.42 | 42.12 | 42.07 | 38.91 |
| Follow | 44.82 ± .00 | 44.82 | 44.77 | 44.77 | 26.43 |
| Uniform | 48.24 ± .76 | 48.23 | 48.32 | 48.33 | 42.77 |
| Random | 57.10 ± .57 | 57.07 | 56.39 | 56.40 | 42.80 |
| Route | 56.71 ± .56 | 56.69 | 56.11 | 56.06 | 42.27 |
| Role | 55.75 ± .55 | 55.76 | 56.04 | 56.03 | 40.99 |

On first-key recall and ordinary binding with rewrites, Follow reached 70% in every seed by update 40, or 81,920 total input positions and 640 examples per task. Median training time was .662 s. Random, Route and Role had median 80 updates on each target. B01, A and Hard did not reach either threshold by step 320. Uniform reached it only on ordinary binding. This is a narrow learning advantage for providing the appropriate relation. An exact last-write dictionary needs no optimization for the given grammar.

### Transfer and ablation

The [main transfer probe](../results/s4/transfer/transfer.csv) and [follow-up](../results/s4/role/transfer/transfer.csv) used fresh 384-case batches, with paired perturbations. New keys and values use IDs absent from the training input grammar. Under tied output training, unused input rows still receive output gradients. Renamed values have no supplied mapping to the unchanged answer IDs. Consequently a consistent new label assignment is not identifiable without additional evidence.

| Model | New keys, first recall | New keys, overwritten binding | Mirrored binding | 56 simultaneous keys, full window |
|---|---:|---:|---:|---:|
| B01 | 30.0% | 56.1% | 60.0% | 34.9% |
| Hard | 38.7% | 40.2% | 41.6% | 29.9% |
| Follow | 100% | 100% | 23.4% | 100% |
| Uniform | 60.2% | 82.9% | 33.1% | 51.2% |
| Random | 35.4% | 54.2% | 23.4% | 46.2% |
| Route | 49.8% | 69.7% | 23.4% | 54.3% |
| Role | 99.5% | 99.8% | 25.0% | about 85% |

Route's first-layer successor weight averaged .783 across familiar query panels and .248 on fresh keys. The [geometry-only follow-up](FOLLOWUP.md) made the control invariant to renaming. It retained the input-dependent value and gating paths. Its first-key scores by seed were 98.44%, 100%, 100%. Follow still won with less control. Inserting 48 filler tokens preserved the strong retrieval scores for Follow and Role. With 56 bindings, restricting Follow to 16, 64 or 128 positions gave 26.4%, 60.7% and 100%. This test truncates the inputs before prefill. It does not implement a compressed cache. New value IDs reduced Follow to 22.5% on overwritten binding. Reversing pair order makes the needed value precede the key. The fixed successor operation then retrieves the wrong element.

## 3. Other computational principles

### Compiled reuse and adaptation

[Timing data](../results/s4/reuse/cost.csv) cover permutation composition, symbol rewrite, irreversible writes and branching, three seeds, 1,024 programs of 128 operations. Primitive semantics are known. Calibrate on 128 length-16 programs. Use the median of seven CPU timings per run, then average across tasks and seeds. The 16-entry methods share slot capacity. The exhaustive control uses more storage. Including setup and any refresh, costs in milliseconds per batch were as follows.

| Workload | Direct | Fixed 16 | Random 16 | Frequent 16 | Exhaustive |
|---|---:|---:|---:|---:|---:|
| Recurring blocks | 1.254 | 2.865 | 2.776 | .986 | 1.050 |
| Independent instructions | .913 | 2.456 | 2.726 | 2.743 | 1.054 |
| Unseen blocks | 1.318 | 2.780 | 2.922 | 2.572 | 1.010 |
| Known renaming | 1.982 | 3.408 | 3.411 | 1.775 | 1.755 |
| Changed primitive, refreshed | 1.350 | 3.009 | 2.723 | 1.127 | 1.373 |

All refreshed outputs were exact. On repeated motifs the frequent library reduced dependent lookups from 128 to 32. Cold cost fell from 1.225 to .963 microseconds per correct program. Setup averaged .075 ms. At alphabet and state size six, persistent arrays cost 5,952 bytes for 16 entries versus 67,392 for the full table. The direct method stores no macro library. [Scalar timing](../results/s4/reuse/scalar.csv) reversed the ranking even before setup, at 4.80 microseconds direct and 5.82 with frequent blocks. An invalidated library left in use scored 17.8%. Known renaming requires an explicit decoder. Motifs were aligned and highly concentrated by design. No automatic discovery of primitive meaning or arbitrary program boundary was demonstrated.

A separate [few-shot control](../results/s4/identify/rules.csv) starts with 96 explicit programs covering both neighborhood directions, first or last occurrence and 24 output permutations. Across 384 episodes, each support example had seven pairs and the 128 queries had 28 pairs with disjoint key IDs. At 0, 1, 2, 4, 8 and 16 examples success was 25.0%, 37.5%, 49.6%, 86.3%, 99.2% and 100%. At eight examples the mean support-processing time was 111 microseconds and the 128-query batch took 223 microseconds. A fixed latest-successor decoder scored 31.0%. This test supplies a small realizable rule language and known value alphabet. No support examples contradict the hidden rule. It cannot justify claims about general program induction.

### Incomplete observations and false repair

[Predictive study](../results/s4/evidence/scores.csv) · [Allocation, posterior and mistakes](../results/s4/evidence/cost.csv). Each model receives up to 128 length-64 traces. Actions are observed, 35% of output observations are missing, and the remaining generator has either zero or 10% bit flips before masking. The Bayesian predictor receives observed symbols only. It uses no true latent states, transition table, class count or extrapolated observations. The output alphabet is binary. Evaluation uses 32 fresh traces and scores the clean bit. Average log loss across three seeds, five process types and both noise levels follows.

| Training positions | Depth 0 | Fixed 3 | Fixed 6 | Uniform mixture | Evidence mixture | Selective replacement |
|---|---:|---:|---:|---:|---:|---:|
| 512 | .532 | .518 | .674 | .521 | .417 | .498 |
| 2,048 | .530 | .406 | .650 | .465 | .371 | .479 |
| 8,192 | .530 | .330 | .589 | .409 | .331 | .461 |

The evidence mixture was more sample-efficient at the smallest budgets. Fixed depth three caught up. At 8,192 positions the mixture scored .205 on the aliased 32-state process, .440 and .655 on reversible 6 and 32, .301 on many-to-one 16 and .054 on delayed 16. The rare delayed transition makes low loss possible even when it is unseen. A privileged L* control used exact membership and equivalence queries on the clean machine. Its size and query cost are recorded, outside the passive comparison.

At full budget, the selective rule corrected 5,012 errors and introduced 14 on clean streams. With bit flips it corrected 919 and introduced 25, while missing 9,745 depth-zero errors. The mixture itself was confidently wrong 58 times with flips. Model uncertainty is finite and misspecified. Storing all seven count maps required about 409–481 kB per full-budget fit by serialization. Risk reduction does not imply free correction.

[Internal corruption test](../results/s4/repair/repair.csv). In frozen Follow models, build support sets from one training batch of projected activations without labels. Test 384 overwritten bindings per seed. Moderate added noise was entirely detected but raw accuracy stayed perfect. Substituting another example's valid cached rows dropped accuracy to 27.6% while raising zero flags on familiar keys. Clean unseen keys raised 58.5% flags. No intervention improved any answer. Average clean-regime repair took 94 ms versus 19 ms for full recomputation from the stored input. The support arrays used 62,336 bytes on average. This failure directly qualifies Stage 2 and 3. A point can be on the learned support and still be the wrong state for this history.

## 4. Hardware and accounting

All neural model comparisons ran on one local RTX 4060 Laptop GPU in FP32. Common budgets use linear interpolation within the smallest observed final budget across models and seeds. The elapsed clock begins before model setup and includes data transfer, validation and any intervening save through the scored checkpoint. It excludes final serialization after the score. The warm clock begins after the first validation. Training seconds include synchronized forward, backward, clipping and optimizer steps. Full trial wall time additionally includes checkpoint export and timing. Group startup, common warm-up and data preparation are included at wrapper level. No hidden structure search is needed at inference beyond relation formation and routing, which are in the timings.

| Language model | Trainable / structurally used scalars | Inputs/s | Train / trial s | Peak MiB | Prefill ms | Decode ms | Decode tokens/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| B01 | 631104 / 631104 | 79,111 | 1.95 / 3.80 | 284.5 | 5.07 | 7.69 | 130 |
| A | 631104 / 631104 | 51,843 | 2.97 / 4.20 | 280.9 | 4.60 | 2.95 | 383 |
| Hard | 631232 / 631232 | 86,194 | 1.82 / 2.97 | 296.2 | 3.30 | 2.86 | 365 |
| Follow | 630976 / 630976 | 93,571 | 1.66 / 2.66 | 292.7 | 2.50 | 2.39 | 421 |
| Uniform | 630976 / 630976 | 96,091 | 1.63 / 2.62 | 273.4 | 2.61 | 2.93 | 384 |
| Random | 630976 / 631360 | 94,394 | 1.64 / 2.88 | 282.5 | 3.43 | 3.32 | 344 |
| Route | 631360 / 631360 | 80,236 | 1.93 / 3.21 | 289.3 | 3.75 | 4.07 | 281 |
| Role | 630994 / 630994 | 90,398 | 1.71 / 2.91 | 259.4 | 3.36 | 3.77 | 277 |

Training uses the full output vocabulary with tied weights counted once. Structurally used scalars include frozen Random projections and all potentially selected rows. One token uses just one Role row per layer. FP32 parameter storage is four bytes per scalar. Batch-one prefill uses 64 inputs. Decode repeatedly predicts one token from a fixed cache. Mean of medians and mean of reciprocal medians need not be inverses. Peak allocation covers training and validation. [Registry](../results/s4/report/runs.csv) includes p95, memory, clipping and hashes.

[Inference sweep](../results/s4/bench/inference.csv) varies widths 48 and 64 with different vocabularies, batch 1 and 16, lengths 16, 64 and 256, and FP32, FP16 and BF16 for B01 and Route. It uses seed 503 and repeated input patterns. At 64 positions, FP32 batch-one state bytes were 65,680 for B01, 33,408 for Route, 4,224 for Hard and 512 for A. At 256, B01 and Route rose to 262,672 and 133,632 bytes. The 64-position last-logit prefill arithmetic proxies were 15.75 and 14.76 million product FLOPs and one-step proxies 1.295 and 1.263 million. At batch 16, length 64, measured aggregate step rates were 2,622 and 3,934 tokens/s. FP16 Route did not speed up the 64-token decode. Maximum cached/full logit differences across the sweep were 2.18×10⁻⁶ in FP32 and .0078125 in BF16. Training did not use reduced precision.

The [dispatch diagnostic](../results/s4/bench/meta.json) measured about 12.3 microseconds of host time per tiny eager call and 466 microseconds for index formation at batch one and length 64. These include framework costs. Pure kernel-launch latency and device traffic counters were unavailable. The dynamic relation computation remains quadratic at prefill and retains a growing cache. Reported arithmetic proxies omit comparisons, reductions, optimizer and memory traffic, approximating training as three forward product counts. Long-context hardware superiority is unestablished.

**Total resources.** 56 fits including pilots, 10,720 trial updates, 19,619,840 input positions, 4,874,240 targets, approximately 20.52 trillion training product FLOPs, 159.90 synchronized training seconds and 229.85 summed trial wall seconds. The seven [GPU wrappers](../results/s4/report/meters.csv) including the separate inference benchmark used 302.30 seconds, 300.03 sampled seconds and 5.40 kJ of GPU energy including display activity. Mean device utilization in the original language and mixed panels was 27.0% and 29.8%. Six discarded warm-up updates and their runtime were inside wrappers and outside the trial update count. CPU probes, failed diagnostics and tests are separate in the [ledger](../COMPUTE_LEDGER.jsonl). Some CPU work overlapped GPU training. Full system electricity, driver traffic, preparation and analysis were not separately measured. External cloud spend was USD 0.

## 5. Independent critique and Pareto decision

This is a separate adversarial analysis of the recorded results by the same researcher. No external or independent human reviewer signed off. The [challenge code](challenge.py) recomputed aggregates from raw JSON, checked the primary transfer cases against training, intervened on the learned router and compared independently implemented memory rules. No identical input was found in the checked primary cases.

1. **Task weighting reverses the winner.** [Removing the two retrieval families](../results/s4/challenge/removal.csv) moves Random from first overall to 42.80%, versus B01 at 59.14%. The headline aggregate is fragile.
2. **Geometry explains much of the apparent learning.** [Resetting Route's projection](../results/s4/challenge/ablation.csv) retained 97.2% of first-key accuracy and 97.8% binding accuracy on familiar keys. On renamed keys resetting cut the scores from 49.8% to 44.6% and from 69.7% to 63.5%. Random still learns its upstream inputs. Neither router earns a new adaptive-learning claim.
3. **Simple controls are formidable.** [Exact last-write lookup](../results/s4/challenge/controls.csv) solved both renamed tasks in about 2.2 CPU microseconds per correct query with the supplied grammar. Width-64 delta memory got 100% on rewritten binding and 99.7% on first-key recall. Additive memory got 63.4% and 100%. A layout-aware control solved mirrored inputs. These controls have different supervision and compute. They prevent reading the neural retrieval result as a general reasoning breakthrough.
4. **Timing is contingent.** Role ran in a later process. The laptop also performed CPU diagnostics. Seeds shared development examples, synthetic clipping rates were near one for several models, and models had a shared schedule without separate tuning. Task count, data, length, model size and clocks are too limited for general scaling claims.
5. **What remains useful.** Follow occupies a useful retrieval and simplicity tradeoff. Role improves renamed transfer relative to content routing while retaining overwrite ability. Uniform is a fast language control. B01 and A preserve broader sequence and language competence. The frequency library and predictive mixture have restricted low-cost or low-data regimes. No single candidate dominates across quality, learning, execution, information preservation and complexity. Reject additional routing or codebook complexity as a universal backbone. No hybrid integration is justified.

[73 regression tests](../results/s4/tests.txt) passed. All 56 final weight archives are under version control. [Independent CPU replay](../results/s4/report/replay.csv) verified 448 scores with maximum absolute differences of 1.91×10⁻⁶ nats and 4.48×10⁻⁹ accuracy. No frozen evaluation score, public ranking, release claim or architecture promotion follows.

## 6. Selected publication checks

The [full screen](SCREEN.md) links the candidate families to their sources. Four comparisons are particularly important to the novelty decision.

- **Reusable blocks.** C. G. Nevill-Manning and I. H. Witten, [Identifying Hierarchical Structure in Sequences](https://arxiv.org/abs/cs/9709102), 1997. SEQUITUR infers a hierarchy of repeated phrases. The measured compiler uses aligned blocks of fixed length and requires the primitive actions to be given.
- **Renaming.** Brenda S. Baker, [Parameterized Pattern Matching](https://www.sciencedirect.com/science/article/pii/S0022000096900033), Journal of Computer and System Sciences 52(1), 1996, pp. 28–42. The renamed-key probe tests only a restricted equality relation. It supplies the operation that establishes the correspondence.
- **Conditional selection.** Yinpeng Chen and colleagues, [Dynamic Convolution](https://openaccess.thecvf.com/content_CVPR_2020/papers/Chen_Dynamic_Convolution_Attention_Over_Convolution_Kernels_CVPR_2020_paper.pdf), CVPR 2020. The common operation is input-dependent weighting. Here weights select among source positions with shared projections. The ablations limit the claim for learning those weights.
- **Correction.** J. J. Hopfield, [Kinetic Proofreading](https://doi.org/10.1073/pnas.71.10.4135), PNAS 71(10), 1974, pp. 4135–4139. The computational analogy motivates charging the cost of additional verification and recording false corrections. It supplies no mathematical guarantee for the cache detector.
