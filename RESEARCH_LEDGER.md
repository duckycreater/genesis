# Research decisions · 19 December 2026

## Stage 6 decision

**INCONCLUSIVE. G1 open. Stop architectural development of the tested mechanism.** The [Stage 5 audit](results/s6/audit/meta.json) reproduced the selected-branch findings. [Independent target draws](stage6/PLAN.md) confirmed four-label success across 216 related clean trials when twelve landmark correspondences were given. The same span failed outside its support. A supplied fixed symmetry matched its performance. The [review](stage6/REVIEW.md) identifies standard low-rank multi-task learning and affine alignment as sufficient explanations.

The [blinded policy comparison](results/s6/report/lifetime.csv) gave 648/648 successes for each policy. Learned reuse took 269.04 ms against 146.18 ms raw, and consumed 5,760 source labels to save 5,184 target labels. Hidden changes defeated retention and semantic answers were constant. No new neural architecture was admitted. Preserve these falsification controls. Only new evidence on independently specified, economically matched tasks with non-degenerate semantic performance would reopen the case. [Full decision](stage6/REPORT.md).

## Stage 5 decision

**INCONCLUSIVE. G1 open. No scaling.** The [decision packet](stage5/REPORT.md) distinguishes supplied-rule selection, bounded composition, fitted subprograms, rejection and predesigned basis expansion. [Prior art](stage5/REVIEW.md) and [contracts](stage5/CONTRACT.md) explain the assumptions. [Registry](results/s5/report/runs.csv) includes all 15 new random-initialization fits. [CPU replay](results/s5/report/replay.csv) verified 135 scores.

The three-step path was recovered with four examples, matching ordinary beam search. A source graph supplied reusable internal computations for two related branches. Coordinate reversal broke transfer. Compiled prefixes paid on repeat workloads but cost more on independent ones. Hidden drift led to 1,737 damaged correct outputs. Uniform-prior elimination explained much of the apparent learning advantage. Simple frequency mixing beat longest suffix on English and Python NLL. Retain the controls, reject a new foundational claim and test lifetime costs against source-free induction before further architecture work.

## Stage 4 decision

**INCONCLUSIVE. G1 open. No scaling.** The [research screen](stage4/SCREEN.md) admitted finite composition, relational selection and predictive histories to controlled tests. [Operator contracts](stage4/CONTRACT.md) describe the assumptions. The [decision packet](stage4/REPORT.md) records all fifteen findings and the adversarial reassessment. [Stage 4 registry](results/s4/report/runs.csv) covers 56 fits. [CPU replay](results/s4/report/replay.csv) reproduced 448 development scores.

Follow solved both renamed-key probes but fell to 23.4% on reversed binding. A dictionary solved the original layout without training. Removing the two retrieval families reversed the structural lead. Retain simple controls and reject general adoption of the learned router. Reuse paid for repeated blocks only. Short histories and uncertain mixtures helped under limited evidence but valid substitutions defeated automatic repair. Uniform led at a short elapsed language budget while B01 and A led at equal inputs. No foundational novelty established.

Next test partial, conflicting evidence under joint changes of layout and names. Measure whether the system can abstain when no supported rule fits and transfer to real code scopes. No change to the canonical gates or frozen evaluations.

## Stage 3 decision

**INCONCLUSIVE. G1 open. No scaling.** The [state audit](stage3/AUDIT.md) reproduced all original prefix-trained tables. Recovering intermediate states by successor tests exposed a two-phase code even in terminal-only models. An unknown-count fit recovered all six systems using training hidden states without reading the head. Prior label supervision, phase selection and dependence on the alphabet limit this result.

Direct fitting on binary observations tied the successful neural extractions. Many-to-one actions, rare delayed events, noise and extrapolated pseudo-observations caused failures. Hard routing transferred across task tags and failed on novel key IDs. At common elapsed budgets its small mean structural lead reversed on two of three seeds. The Transformer led English and code at equal inputs. Compulsory quantization damaged filtering. Retain the diagnostic controls. No novel general-purpose principle has been established.

Read the [Stage 3 packet](stage3/REPORT.md), [mechanism review](stage3/MECHANISMS.md) and [canonical state](CURRENT_STATE.md).

## Stage 2 decision

**INCONCLUSIVE. G1 open.** The original 44 completed local checkpoints reproduced their final development metrics exactly. Selector tie ambiguity is bounded. Original Genesis archive reproduction remains blocked. The [audit](stage2/AUDIT.md) records what was verified.

Reject long-horizon robustness for the raw N recurrence. All three prefix-trained models encoded an exact finite S3 action at class prototypes. At length 1,024, replacing the first-layer state after each step raised endpoint accuracy from 17.0% to 100%, with 93.6% exact paths. Terminal-only training and cluster extraction supply counterexamples. At 256 distinct examples per fit, a supplied finite basis and stochastic dictionary recovered 15 of 15 task-seed tables versus 9 of 15 for free matrices. Autonomous discovery remains unresolved.

N led the non-S3 synthetic macro at equal inputs and estimated arithmetic work, then lost at equal wall time. It also regressed on language and code. Keep the simpler controls. No escalation to general scaling. See the [full decision packet](stage2/REPORT.md), [operator analysis](stage2/OPERATORS.md), [timing and run registry](results/s2/runs.csv) and [current gate status](CURRENT_STATE.md).

## Stage 1 record

## H1 · Does a noncommuting transition help learn order?

**INCONCLUSIVE for promotion. Retain N as a specialized control.** All three seeds show a large effect on short S3 programs. Strong seed dependence at greater lengths and a loss on language argue against scaling this model.

An operation permutes three objects. There are six possible operations and six final states. The network sees operation IDs 1–6, never the true transition matrices. It predicts final permutation IDs 8–13 over the full 16-token head. A uniform guess among valid states scores 16.67%. Balanced dev sets are fixed within each panel. Equal inputs and order per seed within a panel were verified by SHA-256. All models are random, two layers wide 64, with shared training code. Numbers are development means over 19, 43 and 71. All runs, including unfavorable seeds, are in [metrics](results/metrics.csv).

The initial length-eight, final-only experiment at 300 updates could not distinguish the models. N averaged 16.41% on length 16 versus 16.88% for positive recurrence and 17.01% for B01. **FAIL** as a discriminating task at this budget. The follow-up used length four, held out 192 balanced sequences, and supervised every prefix. Each model trained on 51,200 sequences drawn with replacement from at most 1,104 distinct sequences. These are repeated exposures. All models use the same labels. A third panel isolates terminal-only loss for N. Extended controls get twice the updates and a correspondingly longer schedule.

| Model and training | 4 steps | 8 steps | 16 steps | Mean train seconds |
|---|---:|---:|---:|---:|
| B01 Transformer | 40.63% | 14.24% | 17.88% | 4.03 |
| A positive | 52.08% | 17.36% | 15.97% | 4.57 |
| S signed | 89.24% | 41.49% | 17.01% | 4.34 |
| R scaled rotation | 85.76% | 26.56% | 14.76% | 8.09 |
| N two reflections | 100% | 99.83% | 84.03% | 8.07 |
| N terminal only | 100% | 100% | 91.49% | 8.03 |
| B01 extended | 51.91% | 17.19% | 19.79% | 8.05 |
| S extended | 93.06% | 47.05% | 22.92% | 8.44 |

At step 100 N already reached 100% on the four-operation dev set in each run. At step 400, length-16 scores were 83.85%, 100% and 68.23% (sample SD 15.89 points). R and N have similar elapsed time, different parameter counts and different geometry. N has 109,920 parameters versus 99,776 for S and R and 107,840 for B01. Extra intermediate supervision is unnecessary for the observed N result. Three seeds and an exploratory change of difficulty do not establish a population effect or a learning-efficiency ratio.

**Independent check in code.** A CPU serial execution and a separate permutation oracle reproduced every short-panel final accuracy. A fresh stress sample used 384 programs per length with one changed initial operation and one inserted inverse pair. At 8, 16, 32, 128 and 256 operations, mean accuracy was 99.22%, 84.03%, 61.11%, 30.73% and 20.49%. At 32 operations the seeds ranged from 34.11% to 98.44%. At 256 operations only 3.99% of pairs were both correct after changing the first operation. The apparent rule breaks down. See [paired measurements](results/stress_metrics.csv). This check shares model code. There has been no independent human or external replication.

### Language guardrail

One seed, 153,600 training targets each. Development NLL is measured in nats per token on 40 fixed windows per domain, 2,560 targets each. Only one document or repository per domain and split, so document-level uncertainty cannot be estimated. A learned 8,192-entry byte BPE, context 64 and a 17 to 3 domain split were used throughout.

| Model | English | Code | Train seconds | Steady input tokens/s | Peak allocated MiB |
|---|---:|---:|---:|---:|---:|
| B01 | 8.0529 | 8.2825 | 1.31 | 127,400 | 250.5 |
| A | 8.0912 | 8.3311 | 1.98 | 79,278 | 263.8 |
| S | 8.1029 | 8.3373 | 1.93 | 79,165 | 270.9 |
| R | 8.8501 | 8.9235 | 12.26 | 12,582 | 303.5 |
| N | 8.8834 | 8.9345 | 8.89 | 17,275 | 355.2 |

B01 had the lowest losses. Keep A as the observed recurrent LM control. N's English loss was 0.79 nats above A at matched data. This was a smoke run, with no matched-compute noninferiority test. R/N required FP64 scan accumulation and use dense reference matrices. Whole-model throughput cannot be inferred from linear-time recurrence arguments. No empirical scaling slope, energy-per-success advantage, ranking or flagship capability follows.

## D2 · Does overwrite improve memory?

**FAIL for universal superiority. PASS for numerical reconstruction of the 72 reported cells.** At 16 random keys delta scored 99.125% versus 99.938% for addition. Rewriting half reversed that comparison to 98.125% versus 58.875%. At 64 rewritten keys delta fell behind again, 55.141% versus 68.453%. With 16 near-paired keys it scored 50.313%. The immediate unit-key update is exact at beta one, but a later write changes another read in proportion to the dot product with the new key. The 128-key FIFO receives the original queries and stores exact class IDs. At 64 random keys, reducing the FIFO to 60 slots drops accuracy from 100% to 93.83%. A count limit alone does not establish byte or latency parity. Learned keys and updated queries remain untested.

## Genesis · Does reusing ambiguous meanings help?

**PASS for the bounded-distribution replication under the stated generator. INCONCLUSIVE for efficient neural inference.** The ordered dynamic program is an instance of [variable elimination](https://arxiv.org/abs/1302.3572). Sharing a binary latent twice changes the transition by r(1−r)(A−B)² even for noncommuting matrices. Exact output agreed with independent enumeration on all 9,000 instances. All 48 section 96 accuracy/work cells, 20 section 98 nontiming cells, 12 section 99 event counts and 16 section 100 nontiming cells matched. [Source comparison](results/audit.csv) contains both values.

| Method, 3,000 B cases | Top-1 | Brier | Mean transitions |
|---|---:|---:|---:|
| Independent | 28.13% | 0.7426 | 73.98 |
| Two live bindings | 31.10% | 0.7328 | 102.17 |
| Exact | 32.87% | 0.7234 | 199.60 |
| 16 samples | 30.90% | 0.7675 | 192 |

Two bindings gained 2.97 points over independent resampling, paired bootstrap 95% interval [1.47, 4.57], 2,000 draws, seed 123, unadjusted. Work rose 38.1%. On 289 examples the approximation moved farther from the exact distribution. At seed 200156 it changed a correct prediction to a wrong one. No-repeat example ABCDEF gave identical distributions. The 0.20-point gap to 16 samples offers little evidence for choosing the bounded method on top-1.

**FAIL for full reconstruction of section 97.** Only 10/24 entries match using five-place rounding, treating trailing zeros as suppressed. Ridge selects 34.2333% versus 34.2000% reported. The training length column is constant and must have a specified zero-variance convention. Stable sorting and default NumPy ordering pick different tied cases. Random-selector seed and tie handling remain unspecified. Independent reseeding for each sample count failed to reproduce section 100. Consuming one generator stream per case in order 6, 8, 11, 16 resolved it. These are forensic reconstructions on already published examples. They cannot serve as sealed tests.

**Additional control.** [Bit-parallel simulation](https://arxiv.org/abs/2612.07223) suggests encoding all 64 assignments in bit vectors. On 3,000 fresh cases, exact packed counting scored 35.53% versus 31.20% for MC16. The three process medians were 15.1–16.8 microseconds for packed, 17.7–19.8 for ordinary sampling and 53.2–59.5 for dictionary elimination. Same examples repeated for timing. A stronger comparison gave both algorithms the same bit operations on 500 fresh problems per size. At six names exact took 14.3 versus 13.6 microseconds. At twelve it took 49.65 versus 28.6. Exact had lower Brier at every tested size, yet top-1 varied in sign. **Reject the general speed claim.** The algorithm has exponential storage, assumes uniform binary choices and lacks a direct weighted neural extension. These runs omit parsing, RNG construction and structural mask precomputation.

## Mathematical and experimental review

- The rank-bank update sums to U times a vector regardless of J. Rank at most r applies to the change inside one block. Neither high router entropy nor independent input projections remove this restriction. A positive softmax weight is insufficient to guarantee a nonzero gradient. Use homogeneous, static, and rank-matched controls before attributing reuse.
- The linear parts of A/S and fixed-plane R commute. Affine maps can still encode order through translations. Even 0.5x+1 and 0.5x+2 give different compositions. N with two nonzero reflections has determinant +1 before damping and fixes the complement of their span. It cannot realize all four-dimensional orthogonal maps. Near-zero vector normalization can have a large derivative. [Negative eigenvalues](https://arxiv.org/abs/2411.12537) and [Householder products](https://arxiv.org/abs/2502.10297) are direct prior art.
- A uniform contraction gives the stated geometric bound. Sigmoid values strictly below one in real arithmetic do not supply a uniform gap in finite precision. C02's window construction is algebraically sound for contiguous valid tokens, but padding holes change physical offsets. Inversion fails after reset. Two stacks amortize work yet retain a linear number of records in the summed window sizes and can have O(W) transfers.
- The stated 21,632 bank MACs and 2,097,152 head MACs check out. Dense 20B × 400B training yields 4.8×10²² FLOPs under 6PD, about 111 times 1,200 hours at 100 TFLOP/s. This is an arithmetic scenario. No target hardware or provider forecast has been validated.
- Sections 87 and 108–109 use conflicting G labels for inspiration and papers. The introduction's first-gate shorthand also differs from section 54. Use section 54 and the actual bibliographies. [Prior-art index](prior_art.csv) checks links and topics at metadata or abstract level. Full-code equivalence, full-paper review and benchmark protocols are outstanding. No scientific priority claim.
