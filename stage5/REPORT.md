# Project Genesis | Stage 5 research decision

19 December 2026 · **INCONCLUSIVE · G1 OPEN · No architecture promoted**

**A fitted subprogram transferred to a related computation. Its advantage disappeared when the input coordinates changed.** In a deliberately favorable follow-up, internal graphs from a conditional regression tree gave exact predictions on two related tasks after 16 examples. Their first-use cost exceeded direct refitting. Reusing stable, recurring traces saved CPU time in a separate experiment. The evidence does not establish that the learned graph and the measured execution saving can be obtained jointly.

[Protocol](PLAN.md) · [Additional challenges](CHALLENGE.md) · [Prior art](REVIEW.md) · [Contracts and supplied assumptions](CONTRACT.md) · [Reproduction and gates](../CURRENT_STATE.md) · [Neural registry](../results/s5/report/runs.csv) · [Compute ledger](../COMPUTE_LEDGER.jsonl)

![Stage 5 learning and reuse curves](../results/s5/report/summary.png)

## Decision against the fifteen questions

PASS describes a bounded observation. FAIL identifies a counterexample to the specified broader claim. These are development results. No canonical gate has been changed.

| Question | Status | Finding |
|---|---|---|
| 1. Unsupplied rule | PASS | Search inferred multi-step paths from examples. Regression induced conditional graphs and numerical coefficients without a supplied solution. |
| 2. Merely catalogue selection | FAIL for that explanation across all tests | E57 is finite feature selection. E51 generates paths inside a bounded grammar. E52 also fits continuous parameters and branch structures. Every method has a supplied outer language. |
| 3. New reusable abstraction | PASS, restricted | A fitted internal graph became a feature for a new enclosing computation. It was unavailable as a named primitive. |
| 4. Unfamiliar representations | FAIL | Relational paths tolerated fresh symbols. The learned graph failed coordinate reversal. Restoring the mapping was privileged. |
| 5. Recognize invalidity | PASS, conditional | Held-out residuals rejected a sine function. Bound checks missed valid substitutions, but predictive checks detected them in stable contexts. Hidden drift defeated verification. |
| 6. Revise while retaining knowledge | FAIL | Online fitting adapted after changes. Retention of the first capability fell to zero on an inverted mapping with no context label. |
| 7. Preserve uncertainty | PASS, bounded | Symmetric likelihoods retained tied explanations. Beam pruning, model misspecification and resets lost alternatives. |
| 8. Reduce total execution cost | PASS, conditional | Recurring traces and shared prefixes repaid construction and maintenance. Independent traces incurred overhead. |
| 9. Reduce subsequent learning cost | INCONCLUSIVE | Related tasks needed fewer labels. A source-free elimination control was cheaper in E57. E52 transfer required a favorable library and original fit. |
| 10. Improve language or code modeling | FAIL for distinctive benefit | Suffix prediction helped both domains against the raw neural models. Simple frequency mixing achieved lower loss on every source. |
| 11. Necessary assumptions | PASS for identification | Known token equality, bounded offsets, named coordinates, available polynomial features, observed action traces and relevant evidence were decisive. |
| 12. Existing explanations | PASS for focused review | Programming by example, model trees, shared expressions, Bayesian filtering, cache prediction and compilation suffice. |
| 13. Foundational novelty | FAIL | N0 mechanisms and at most N1 variants. No demonstrated N2 interaction or stronger basis. |
| 14. G1 promotion | BLOCKED | G1 remains open. Stable P0 training, complete candidate tiny-overfit evidence and independent review are outstanding. |
| 15. Most decisive next test | INCONCLUSIVE prediction | Lock an independently generated stream of new compositions, hidden coordinate changes and irrelevant tasks before fitting the library. Compare lifetime cost and accuracy against source-free synthesis with the identical grammar. |

## Protocol and scope

Three paired seeds 601, 607, 613. All 15 neural fits began from random initialization. All original evidence remains intact. The six-source language panel preceded the main synthetic study. Stage 4 implementations supply the training loop, neural controls and portable checkpoint reader. The original [test boundaries](../REQUIREMENTS.yaml) remain in force. No external teacher, paid workload, frozen evaluation or larger model was used. Raw records include the unsuccessful cases. No comparison in this packet constitutes a confirmation trial. Fixed seeds and shared examples are correlated. Small differences should not be interpreted as statistically established.

## E58 | English and Python first

[Source manifest](sources.json) records URLs, versions, licenses, content and token hashes. Training uses the existing training-only BPE and the same Pride and Prejudice and Click split. Development uses Frankenstein, [A Tale of Two Cities](https://www.gutenberg.org/ebooks/98), [The Adventures of Sherlock Holmes](https://www.gutenberg.org/ebooks/1661), Flask, [Requests](https://github.com/psf/requests/blob/v2.32.3/LICENSE) and [attrs](https://github.com/python-attrs/attrs/blob/23.2.0/LICENSE). Their source groups differ from training. Original hashes were checked. No normalized 16-word training overlap or shared complete training/development window was found. This screen cannot exclude shorter fragments or semantic overlap. Source files were parsed as data. Only local arithmetic and scope templates were executed.

Each baseline used 631,104 parameters, width 64, depth two, 120 updates of 20 × 64 positions, including 17 English windows per update. Each development source contributed 40 fixed windows, 2,560 targets. The same final weights served every cache intervention. A is the diagonal recurrent comparator. B01 is the Transformer control. The following are paired mean natural-log losses and full-vocabulary top-one accuracy.

| Predictor | English NLL | Python NLL | English accuracy | Python accuracy |
|---|---:|---:|---:|---:|
| B01 | 8.046 | 8.309 | 6.2% | 1.3% |
| B01 + token frequency | **7.646** | **7.383** | 4.6% | 3.7% |
| B01 + one-symbol match | 7.892 | 7.536 | 7.3% | 11.9% |
| B01 + longest suffix | 7.886 | 7.535 | **7.7%** | **12.3%** |
| B01 + disrupted links | 8.032 | 8.361 | 5.7% | 1.2% |
| A | 8.051 | 8.333 | 6.2% | 1.2% |
| A + token frequency | 7.645 | 7.395 | 4.6% | 3.7% |
| A + longest suffix | 7.890 | 7.556 | 7.7% | 12.2% |

The frequency control won on loss for each B01 document. Longer matching has an accuracy advantage, particularly in code. Its gain over one-symbol matching is small. The disrupted read changes the returned token while retaining the grouping work. At 582.51 estimated training GFLOPs B01 scored 8.049 / 8.312 and A scored 8.051 / 8.333. At 2.293 elapsed seconds the values were 8.057 / 8.318 and 8.203 / 8.456. These interpolated training comparisons exclude the separately measured cache inference overhead.

On real source text, B01 plus suffix predicted 19.0% of first tokens of argument-name uses, 8.7% for identifiers absent from Click, and 19.2% on repeated capitalized name pairs. These are lexical proxies. The limited AST traversal can include reassignment and excludes nested functions within each scanned scope. It does not establish semantic binding. On 192 four-way examples per task, suffix B01 reached 100% on repeated entity/color and repetition, 52.6% on shadowed scope and 25.5% on modular arithmetic. Four-way scope accuracy with frequency alone was also 52.6%. Cases reuse Stage 4 templates. No free-form program synthesis or semantic entity understanding was demonstrated.

[Chunk scores and counts](../results/s5/text/scores.csv) · [Inference measurements](../results/s5/text/bench.csv) · [Neural learning curves](../results/s5/report/curves.csv)

## E51 | Selecting and composing a relation

The [path generator and induction code](paths.py) vary identities, direction, layout, delimiters, values, distractor keys, missing and contradictory evidence. Each symbolic condition has six episodes per seed and 64 query records per episode. The neural controls use 256 episodes per family and seed, each with one example. The programs get an explicit relational interpreter. The neural controls must process raw tokens. Distinct data draws, output spaces and supervision prevent a direct efficiency ranking.

| Query family | B01 | Follow | Role | Refine, 1 example | Refine, 16 | Finite, 16 |
|---|---:|---:|---:|---:|---:|---:|
| Adjacent | 8.9% | 100% | 25.1% | 100% | 100% | 100% |
| Reverse | 7.4% | 8.1% | 6.2% | 100% | 100% | 100% |
| New key identities | 6.6% | 90.1% | 24.9% | 100% | 100% | 100% |
| New values | 0% | 0% | 0% | 100% | 100% | 100% |
| New layout, keys, values and delimiter | 0% | 0% | 0% | 100% | 100% | 100% |
| Duplicate key | 7.3% | 50.4% | 13.7% | 38.9% | 51.9% | 51.9% |
| Two moves | 9.5% | 6.9% | 6.5% | 57.3% | 100% | 0.2% |
| Three moves | 8.6% | 6.0% | 8.2% | 14.9% | 100% | 0% |
| Absent answer | 0% | 0% | 0% | 0% | 0% | 0% |

The fixed +1 control solved adjacent examples without support. The refined search crossed 80% on two- and three-move families at two examples, with means 100% and 94.6%. Four examples yielded 100% on both. A standard beam matched the clean 16-example results. For three moves the mean number of candidates was 90 for both, versus 258 for the small oracle. Discovery averaged 4.62 ms for refinement and 4.42 ms for beam. Refinement execution took another 175 microseconds per 64 queries. At full accuracy that is about 75 microseconds per correct query including fit. No computational benefit of merging was established.

With 16 examples the method abstained on every unsupported answer. It also abstained on every conflict episode despite perfect point predictions. At one example on three moves it accepted 53.5% of queries and was confidently wrong on 38.5% of all queries. Calibration is insufficient. The missing-evidence case crossed 80% at four submitted examples, two visible. The two-move conflict case crossed at two. Structural search is more powerful than six-way selection but remains bounded by the 258-program language. The hard three-move example is an unfamiliar path within that language. There is no evidence of an invented traversal primitive.

[Per-episode outcomes](../results/s5/paths/paths.csv) · [Matched neural budgets](../results/s5/report/matched.csv)

## E52–53 | Program induction and functional structure

Each task had 768 fitting pairs, 128 calibration pairs and 1,024 independent real-valued queries per seed. The point tolerance was 1e−5. The learned affine tree solved reversal, conditional erasure, a conditional transform, order-sensitive scaling and translation, nesting and context gating. The quadratic extension also solved the continuous polynomial. It rejected the unsupported sine response on all seeds. This is a change of basis within supplied options. It lacks autonomous vocabulary invention. Observing final outputs cannot identify the unique latent order of operations.

On the context task, interning reduced a mean 39 unshared nodes and 511 encoded bytes to 15 nodes and 159 bytes, with prediction time changing from 229 to 66 microseconds per 1,024 queries. Swapping destinations preserved node count and reduced accuracy to 50.3%. Reversing flag order reduced it to 37.8%. Supplying the inverse restored 100%. A fixed-order splitter also reached 100% and used 141 bytes. Learning the split order was unnecessary for this target.

The dense ReLU control missed the strict exact tolerance but obtained mean per-task RMSE .071 against .131 for the adaptive tree including the rejected task. The learned tree's advantage depends on exact, representable structure. The dense training and regression fits differ in optimizer, calibration access, numerical precision and capacity. No broad neural ranking follows.

[All conditions](../results/s5/fold/fold.csv) · [Actual fitted graphs](../results/s5/fold/dag.json)

### Post-inspection transfer challenge

After inspecting the graph, we selected two related but new outer transformations of internal branches, an unrelated conditional and a coordinate reversal. Source roots were excluded. A generic least-squares readout was fitted separately to each internal node. Each seed had 16 trials per family with 512 fresh queries each.

| Target | Parts at 4 examples | Parts at 16 | Fresh tree at 16 | Fresh tree at 128 |
|---|---:|---:|---:|---:|
| First branch | 95.9% | 100% | 13.2% | 80.2% |
| Second branch | 88.9% | 100% | 11.3% | 79.9% |
| Reversed coordinates | 9.9% | 0% | 17.2% | 76.2% |
| Unrelated | 0.5% | 0% | 100% | 100% |

Across these conditions at 16 examples, median fit cost was .435 ms for parts and .640 ms for fresh trees. Including the original graph acquisition and one evaluation raised the parts cost to 8.84 ms versus .68 ms. Quality differs. This is a positive example of within-representation transfer and a negative example for unqualified lifetime savings. The related tasks were selected to expose a known branch and are not an independent confirmation.

[Internal-graph transfer](../results/s5/challenge/parts.csv)

## E54 | Total reuse cost

Median CPU microseconds over 27 paired trials per workload, including discovery through execution of 128 batches of 1,024 states. All methods produced 128 correct batches except where noted. The whole-trace control has the same trigger but can only compile exact eight-action words.

| Workload | Direct | Whole trace | Adaptive prefixes | Decision |
|---|---:|---:|---:|---|
| Repeated | 2,516 | 553 | 692 | Simpler whole trace wins |
| Rare | 2,689 | 2,973 | 3,194 | Reject |
| Independent | 2,528 | 2,921 | 3,038 | Reject |
| Changing every eight batches | 2,560 | 1,861 | 1,975 | Whole trace wins |
| Unfamiliar endings on shared six-action prefix | 2,550 | 2,890 | 1,404 | Adaptive prefix wins |
| Announced semantics change | 2,474 | 641 | 782 | Version invalidation works |
| Hidden semantics change | 2,592 | 589 | 706 | Both caches only 64/128 correct. Reject |

At equal quality, adaptive cost for new endings was 10.97 microseconds per correct batch versus 19.92 direct. The recurring case reached sustained break-even at batch 7 for each seed. New endings needed 8, 10 and 10 batches. We took the first batch after the last loss in the per-seed median cumulative curve. Independent and rare work had no sustained break-even by 128. The prefix schedule and version contract are supplied. No discovery of the primitive semantics is charged here because both implementations receive identical primitive tables.

For unfamiliar endings median component times were 221 microseconds of discovery, 11 verification, 4 storage allocation, 86 selection, 910 execution, 22 maintenance and 144 residual overhead. Component medians need not sum to the median total. The library had one 1,024-byte table, 1,568 serialized bytes with metadata and 125 hits counting the construction call. These numbers depend heavily on vector batch size and the Python implementation. No GPU compilation advantage follows.

[Costs and accuracy](../results/s5/reuse/cost.csv) · [Cumulative timing](../results/s5/reuse/curves.csv) · [Compiled sequences](../results/s5/reuse/programs.json)

## E55–56 | Proofreading, ambiguity and change

The adaptive predictor used only observed support and inputs. On stable tasks it detected and corrected all 3,447 valid wrong entries, 3,527 invalid entries, 1,736 stale outputs, 1,739 wrong bindings and 3,462 corrupted compositions with zero damage. The range check only catches invalid representations. The hidden-change and disagreement tests reverse the safety decision.

| Adverse case | Actual errors | Corrected | Initially correct | Damaged | False-positive rate |
|---|---:|---:|---:|---:|---:|
| Conflicting evidence | 3,516 | 1,232 | 3,396 | 1,049 | 30.9% |
| Unsignaled change | 3,499 | 1,756 | 3,413 | 1,737 | 50.9% |

On hidden change, 1.11 ms of fitting and .43 ms of checking per 48 outputs gave just 19 net corrections across all 144 trials. The verifier can enforce an obsolete rule. **Reject automatic repair without fresh contextual evidence.**

Predictive log loss against clean outcomes across 48 episodes per condition, with predictions made before observation. The input stream has 96 positions. Single, fixed and full denote one winning projection, three mixed projections and nine mixed features respectively. Continuous uses logistic updates. Refine adds features and reweights recent observations following errors.

| Evidence | Single | Fixed | Full | Continuous | Refine |
|---|---:|---:|---:|---:|---:|
| Stable | .082 | .063 | .074 | .117 | .063 |
| Initially equivalent | .082 | .063 | .074 | .102 | .063 |
| Misleading first twelve | .437 | .383 | .379 | .239 | .321 |
| Missing from initial set | 1.499 | 1.396 | .074 | .195 | .155 |
| Changing once | .759 | .729 | .740 | .184 | .194 |
| Original rule returns | .588 | .554 | .566 | .245 | .315 |
| Noisy support | .108 | .082 | .130 | .374 | .277 |

Refine and continuous reached 92.7% average accuracy in the second eight-position block after the switch. Fixed reached 54.7%. Pooled Brier scores were .0497, .0526 and .1328 respectively. Average serialized state sizes were 1,446, 330 and 277 bytes, with update and prediction times of 2.30, 1.70 and 1.76 ms per stream. The reset trades stability for responsiveness. Losing and relearning a rule does not demonstrate retention. Full's success on an initially absent answer relies on including XOR in advance.

[Repair outcomes](../results/s5/belief/repair.csv) · [Uncertainty curves](../results/s5/belief/curve.csv) · [Cost and state](../results/s5/belief/cost.csv)

## E57 | Learning economy

Each of 36 episodes contains eight source tasks and alternative targets from the same starting state. Source tasks heavily favor one bit. The stored library, shared logistic model, fine-tuning and first-order Reptile all use the same 512 source observations. Each target has at most 64 examples and 256 queries. A separate disjoint 256-input panel assesses the earlier mapping. No task identity is provided at prediction time.

| 64-example accuracy | Related | Inverted | Unrelated | Earlier mapping after inversion |
|---|---:|---:|---:|---:|
| Scratch logistic | 83.0% | 83.2% | 84.1% | 16.6% |
| Shared | 92.2% | 7.8% | 49.4% | 92.9% |
| Fine-tuning | 96.8% | 49.4% | 69.9% | 50.2% |
| Reptile | 98.8% | 70.4% | 79.8% | 29.4% |
| Locked library | 100% | 50.5% | 49.6% | 50.7% |
| Reweighted library | 100% | 100% | 100% | 0% |

Median first observed 90% crossing for reweighting was 0, 8 and 8 target examples. Including source acquisition, feature construction, one query and retention assessment, median costs were .403, .486 and .469 ms with approximately 152,192, 154,064 and 154,064 arithmetic operations respectively. Scratch logistic missed the threshold on all 108 targets. Fine-tuning, Reptile and the locked library crossed on all related targets and none of the other two families. Shared crossed on 27 of 36 related targets. Misses are censored.

**Falsification control.** Giving the same 156 signed features to an initially uniform eliminator without any source training achieved 100% on all three families at 16 examples. Median first crossings were 4, 8 and 6 examples, with costs .213, .261 and .232 ms and 39,464, 40,400 and 39,932 arithmetic operations. A median of six lies between individual measurements of four and eight. The original common panel also computes unused source features for scratch, so the cheaper control corrects that disadvantage. A useful prior saved four examples on the related case while imposing a lifetime cost. The representation explains much of the advantage. Opposite labels for the same inputs cannot both be predicted without additional context.

[Per-episode learning curves](../results/s5/economy/curve.csv) · [Source-free comparison](../results/s5/challenge/prior.csv)

## Hardware, accounting and reproducibility

One local RTX 4060 Laptop GPU, FP32, with one GPU process at a time. The [registry](../results/s5/report/runs.csv) includes model, seed, weights, trace and data provenance through each raw JSON. Neural product counts use three forward product counts per training update. They exclude routing comparisons, reductions, optimizer, I/O and memory traffic. Equal time and product comparisons interpolate within observed checkpoints to the minimum final budget. Training time synchronizes each update. Elapsed time includes setup and intermediate evaluation and saving. Complete trial time also includes final serialization and profiling.

| Trial | Params | Training inputs/s | Peak allocated MB | Dynamic bytes | Prefill ms | Decode ms |
|---|---:|---:|---:|---:|---:|---:|
| English/code B01 | 631,104 | 80,850 | 273 | 65,680 | 5.01 | 6.92 |
| English/code A | 631,104 | 50,109 | 282 | 512 | 4.84 | 2.60 |
| E51 B01 | 66,288 | 222,627 | 164 | 39,286 | 4.64 | 5.44 |
| E51 Follow | 66,288 | 244,076 | 158 | 20,094 | 3.54 | 2.55 |
| E51 Role | 66,306 | 209,082 | 169 | 20,094 | 3.94 | 3.78 |

FP32 parameter bytes equal four times parameter count. Figures average per-seed medians at batch one with 64 or 51 input positions. The separate probability-output benchmark includes softmax and uses a 63-token prefix for a 64th step. On B01 at batch 16 it measured 3,861 plain versus 2,581 suffix decode tokens/s, prefill 4.54 versus 5.42 ms. The suffix adds 512 bytes of identifiers per 64-token sequence plus transient matching and distribution buffers. The inference runs used a different process and timing protocol from training. Latency differences between those protocols should not be compared directly.

At 522,240 E51 inputs the eleven-family means were 5.69%, 33.30% and 10.19% for B01, Follow and Role. At 188.08 product GFLOPs they were 5.51%, 33.30% and 10.15%. At 2.057 elapsed seconds they were 5.21%, 32.83% and 7.74%. Follow's equal-input seed means were 32.35%, 33.88% and 33.66%. Adjacent retrieval dominated. No search cost or capacity equivalence with symbolic methods is implied.

All 15 fits total 2,160 updates, 5,621,760 inputs, 1,013,760 prediction targets, 5.257 trillion estimated training product FLOPs, 36.06 synchronized training seconds and 58.20 summed trial seconds. Three GPU wrappers including the additional inference panel took 111.58 seconds. [Power sampling](../results/s5/report/meters.csv) covered 110.83 seconds and about 1.84 kJ including display activity. Training wrappers included two additional discarded warm-up updates. CPU trial times and accounting gaps are recorded in the ledger. Some CPU work overlapped training. No external spend. No system-wide electricity, deployment cost or persistent storage rental was measured.

All [93 tests](../results/s5/tests.txt) passed. All 15 versioned weight hashes and local optimizer files were verified. [CPU reconstruction](../results/s5/report/replay.csv) reproduced 135 development scores to within 1.91e−6 nats and 4.48e−9 accuracy. This is a same-project check. No independent reviewer signed off. Tests do not establish hard generalization. No claim of scaling, release readiness or external rank follows.

## Next experiment, proposed only

Freeze a stream from independently specified generators before inspecting source programs. Mix hidden coordinate changes, unfamiliar compositions and absent rules. Give a source-free solver, a locked library and an adaptive library exactly the same primitive operations, evidence and search budget. Measure full cumulative cost to the same held-out accuracy including acquisition, graph extraction, verification, unsuccessful search and rejected predictions. Include fresh real Python scope tasks and forbid inference-time access to true coordinate mappings. A reliable saving with preserved old behavior and a working abstention option would change the research decision. This is a proposed test, with no measured outcome.
