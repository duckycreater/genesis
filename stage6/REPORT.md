# Project Genesis | Stage 6 decision packet

19 December 2026 · **INCONCLUSIVE overall · G1 OPEN · No candidate advanced**

A learned four-dimensional function space transferred across clean changes of coordinates when the learner had paired landmarks. On the mixed stream it used 25% fewer target labels and 84% more CPU time than fitting each task directly. Accounting for source labels erased the sample saving. Two opposite answers can share the same observable context, so a version archive alone cannot ensure safe reuse.

[Protocol](PLAN.md) · [Identifiability arguments](LIMITS.md) · [Verified research review](REVIEW.md) · [Additional challenges](CHALLENGE.md) · [State and reproduction](../CURRENT_STATE.md) · [Compute ledger](../COMPUTE_LEDGER.jsonl)

![Stage 6 evidence](../results/s6/report/decision.png)

## Eleven decisions

| Question | Status | Assessment |
|---|---|---|
| 1. Transferable functional abstraction | PASS | Source regression recovered a rank-four space. Its internal basis could change without changing predictions. |
| 2. Independent representation changes | PASS, bounded | All 216 related trials on the nine clean encodings reached ≤1% normalized error at four labels with 12 pairs. Unknown unpaired rotations, noise and loss defeated the frozen span. |
| 3. Was the alignment discovered? | INCONCLUSIVE for autonomous alignment | Map coefficients were estimated. Landmark correspondence and the affine hypothesis class were supplied. Shuffling correspondences erased the result. |
| 4. Identifiability | PASS for characterization | Full rank on the observed support, valid paired landmarks or known symmetries, adequate readout examples and preserved relevant information matter. |
| 5. Lower lifetime cost | FAIL | The matched mixed stream took 269.0 ms versus 146.2 ms for direct regression. Only selected recurrent workloads paid. |
| 6. Retention | FAIL for general retention | Two context versions preserved the old response on visible inversion. Silent inversion under the original key drove retention to zero. |
| 7. Advantage over established controls | FAIL | Fixed symmetry matched four labels, a source-free union needed eight, and ordinary common-subexpression elimination matched the execution benefit. |
| 8. Improved semantic or executable performance | FAIL | No improvement over direct behavioral checks. Both neural baselines chose a constant answer. The numerical span was never a language model. |
| 9. Precise operation | PASS | Pull an observed input into common coordinates, project polynomial features onto a learned span, and fit a local linear readout. |
| 10. Fundamental distinction | FAIL | Established multi-task linear representation learning with standard alignment. No N2 interaction or N3–N4 evidence. |
| 11. G1 | BLOCKED | The canonical gate remains open. No qualifying candidate with stable P0 evidence, complete tiny-overfit evidence and independent review. |

## Evidence audit and separation

The [audit](audit.py) re-read the V4.0 reference, checked its canonical hash, verified the Stage 5 experiment and weight hashes and recomputed all non-timing fields of [2,304 transfer rows](../results/s6/audit/parts.csv) and [864 source-free rows](../results/s6/audit/prior.csv). It reproduced the reported 100% at 16 examples on the two deliberately selected target branches, 0% on reversal and unrelated tasks, and the success of source-free elimination. The transfer generator reused particular flag positions and exact numerical branch coefficients observed in the fitted graph. This is why its original result remained exploratory. [Source record hashes](../results/s6/audit/meta.json) describe the pre-Stage 6 audit snapshot.

Stage 1 showed the risk of favorable structured generators, Stage 2 exposed drift, Stage 3 exposed ambiguous observational states, Stage 4 demonstrated the layout dependence of a supplied relation, and Stage 5 separated acquisition from recurring cost. Those results motivate a blind source fit, a matched source-free control and checks for equivalence under more than one encoding. The original Genesis and D2 archives remain unavailable.

The [protocol and generators](world.py) were committed before [acquisition](acquire.py). The six [source models](../results/s6/source/meta.json) were committed before the target evaluator. Separate random streams generate source and target coefficients. Fitting takes only numeric examples. It has no target read path. The same polynomial envelope and population distribution are intentional shared assumptions. Two populations share source design draws for each seed, with different function generators. Three paired seeds, four target draws per seed, population and relationship give **72 distinct target functions**. Nine clean encodings give 648 trials. These repeat the same latent tasks. The remaining unpaired, noisy and lossy strata add 216. No confidence claim assumes 864 independent tasks.

The first target run failed when the zero offset had six entries but the embedded vector had nine. The [failed launch](../results/s6/transfer/failed.txt) remains recorded. A broadcast scalar zero fixed the implementation without changing any sampled distribution, target, metric or threshold. The full run used a fresh directory, [transfer2](../results/s6/transfer2/raw.csv).

## E61–62 | What transferred

A latent input x consists of two three-vectors a and b with independent standard normal entries. In one population labels are random linear combinations of 1, a·a, a·b and b·b. In the other they combine 1, sum(a), sum(b) and sum(a)sum(b). Partial tasks add .35 times an independent general quadratic, and unrelated tasks use a general quadratic alone. New output coefficients are sampled independently. Independent target acquisition does not imply independence of the underlying task families.

The source-free dictionary φ contains 1, six linear coordinates and 21 unique degree-two products. For each source solve a least-squares problem on 96 examples, concatenate ten 28-dimensional coefficients into W and compute a thin SVD. U contains left singular vectors above 1e−8 of the leading singular value. All six fits yielded four columns. A query observation z has affine decoder D fitted from 12 paired observations (z,x), with no target labels. Fit θ to the target support by minimizing the squared error of φ(Dz)ᵀUθ. The actual prediction uses the folded coefficient Uθ. The decoder estimates the inverse on the observed subspace. The original transform is unavailable. The unpaired control sees no pairs. Labels are scalar and are not themselves subjected to an independent hidden output transformation in this panel.

Each trial used 256 independent queries. A success means RMSE divided by query output SD ≤.01. The denominator floor is 1e−12. These percentages report the fraction of **tasks** passing that threshold. They are not mean per-query accuracies.

| Method on clean related targets | Four labels | Eight | 32 | Supplied information |
|---|---:|---:|---:|---|
| Direct raw quadratic fit | 0% | 0% | 100% | Same degree bound, no pairs needed |
| Fresh aligned synthesis | 0% | 0% | 100% | Same 28 monomials, same paired decoder, no source |
| Mean initialization and unrestricted fine-tuning | 0% | 0% | 100% | Source mean plus least-norm correction |
| Frozen coordinates | 23.6% | 23.6% | 23.6% | Source span, no alignment |
| Orthogonal Procrustes | 83.3% | 83.3% | 83.3% | Centered paired orthogonal alignment |
| Fixed invariant features | 100% | 100% | 100% | Privileged population-specific symmetry, estimated alignment |
| Pooled invariants | 0% | 100% | 100% | Explicit union of both populations, no source fit |
| Learned affine-aligned span | **100%** | **100%** | **100%** | Source functions and landmark correspondence |
| Disrupted span | 0% | 0% | 0% | Same rank, coefficient rows shifted |
| Best single source with scale and offset | 0% | 0% | 0% | Hard modular selection |

The clean panel covers identical encoding, axis permutation, signs, affine scaling and shift, full and shared rotations, interleaved layout, embedding in nine dimensions and sum/difference composition. The frozen span succeeded on shared rotations for the dot-product population, as expected. Coordinate interleaving is a limited layout intervention. No arbitrary parser was learned. The separately tested categorical case below covers input and output symbol renaming.

[Four-label landmark challenge](../results/s6/challenge/anchors.csv) found no successes on general affine, rotation or embedded inputs at 0, 2, 4 or 6 landmarks. Seven and twelve succeeded on all 24 trials in each family. Shuffling twelve pairs produced zero successes. This is consistent with the affine rank condition, not a universal minimum for other transformation groups. A partial underdetermined decoder even harmed the already-invariant shared rotation case. On clean partial and unrelated targets the span failed at every budget, including 64. A four-label consistency check on the eight-label budget accepted all 216 related trials and rejected all 432 other clean trials. Fallback solved them at 32 labels. The four-label gate row has no spare validation data and must not be interpreted as verified reuse.

With 64 labels, the median related normalized error for the span was .982 unpaired, .092 noisy and .847 lossy. Direct synthesis solved the unpaired rotations at 32 labels, without recovering latent coordinates. No method met threshold for noisy or lossy related cases. Existence of a good predictor differs from identifiability of the coordinate map. [First crossings and censored rows](../results/s6/transfer2/first.csv) include all methods and trials.

## E63–64 | Functional identity, interventions and execution

[Behavior tests](../results/s6/identity/signature.csv) include 96 randomly permuted six-bit truth tables per comparison type. A deliberately coarse surface tag mislabeled 50% of distinct pairs as equivalent and missed two thirds of equivalent pairs. Behavioral signatures recovered every genuinely equivalent rewrite and reorder. The following are false merges among distinct pairs.

| Disagreement | 2 probes | 8 probes | 32 probes | All 64 |
|---|---:|---:|---:|---:|
| One rare exception | 97.9% | 87.5% | 45.8% | 0% |
| Partial overlap | 55.2% | 7.3% | 0% | 0% |
| Context changes the result | 24.0% | 1.0% | 0% | 0% |
| Same subexpression, different combination | 21.9% | 0% | 0% | 0% |

A single exceptional input is missed with probability 1−n/64 under uniform sampling without replacement. On [renamed eight-symbol operations](../results/s6/identity/symbols.csv), a frozen lookup achieved 13.4%. Exact application of observed name pairs covered and solved 1.5%, 12.6% and 100% of queries at 2, 4 and 8 pairs. There were no wrong accepted predictions. This is a conservative partial map that abstains on missing names. The complete-pair row is an information ceiling. It does not demonstrate discovery of the permutation without correspondence.

On [independent same-coordinate queries](../results/s6/identity/controls.csv), rotating the rank-four basis preserved all predictions. Scrambling ambient feature rows removed every hit. An unfactored ten-program bank with a fitted combination also solved every trial. A depth-two tree with linear leaf models failed this strict tolerance. The shared linear layer was fitted analytically, without a neural optimizer. There is no evidence that adding a learned router is necessary. A hard single-source readout was insufficient.

For ten simultaneous source predictions on 256 inputs, median CPU time was 285 µs when recomputing features for each program, 37.1 µs with ordinary common-subexpression elimination and 38.2 µs with rank factorization including projection of W. [Timing trials](../results/s6/identity/cse.csv) verified numerical equality. The basis is 896 bytes versus 2,240 bytes for W. To reproduce all ten heads, the factorization also needs 320 bytes for readouts. This comparison excludes Python object metadata. Storing W as well would eliminate the storage saving.

## E65 | Contextual reuse

[CPU trials](../results/s6/stream/catalyst.csv) reuse the Stage 5 finite-action generator on fresh seeds. An observable output XOR mask changes every eight calls. All methods receive it. Direct applies the mask after eight maps. Whole and prefix compile the mask into a ninth step. Modulation leaves that last operation outside an adaptive prefix table, allowing it to survive context changes. Compilation triggers, exact verification, dispatch, expiration and maintenance remain inside timing. The manifest of primitive functions is supplied. There is no acquisition of a neural interpreter.

| Median ms for 128 batches × 1,024 states | Direct | Whole | Prefix | Modulation |
|---|---:|---:|---:|---:|
| Frequent | 2.850 | 2.127 | 2.673 | **.987** |
| Rare | **2.900** | 3.568 | 3.605 | 3.433 |
| Independent | **2.908** | 3.523 | 3.720 | 3.414 |
| Changing | 2.871 | **2.124** | 2.520 | 2.226 |
| Announced semantics | 2.853 | 2.096 | 2.456 | **1.083** |
| Unfamiliar endings | 2.882 | 3.683 | 3.094 | **1.798** |
| Silent change | 2.788 | 2.065 | 2.418 | .931, only 50% correct |

Five runs per seed. All other cells gave exact answers. The visible mask change at the hidden transition forced ordinary compiled controls to rebuild, accidentally protecting them. The reusable core missed the change. Peak cached map payload was 4,096 bytes for modulation. Direct had no maps. Sustained [execution break-even](../results/s6/report/execution.csv) for modulation on frequent work was batches 7, 7 and 8. Shared prefixes with unfamiliar endings needed 10, 11 and 10. Independent and rare work never broke even. Reject unconditional reuse and exclude incorrect speedups from matched-quality claims.

## E66 | Retention and ambiguity

[Online sequences](../results/s6/stream/retention.csv) used 24 episodes per seed. Each block presents 32 labeled observations of six signed bits, 12 possible signed projections and an observable context key. Each update decays scores by .85 then adds the signed feature/label products. The current control uses one score vector. Frozen stops after block one. The two-version method keeps at most two context entries and evicts the least recently updated one. Replay retains the last 64 examples and filters them by key. Three keys provide a capacity control.

After a visibly keyed inversion, current-only had 100% active and 0% original accuracy. Two versions, replay and three keys all achieved 100% on both. Frozen retained the original with 0% active accuracy. Claims about retention refer specifically to the original mapping. The two-entry method evicted a third context and needed to relearn the inverted task on its return. Its online accuracy before each update was 92.3% on that block versus 100% for three entries. Under eight temporary contradictory labels its pre-update accuracy was 79.4%, compared with 99.6% for replay. Peak serialized size at block ends was 496 bytes for two entries and 4,212 for replay.

When the original key silently acquired the opposite meaning, the two-version and three-key methods finished with 100% active and 0% original accuracy. Replay ended at 49.5% active and 50.5% original. A [saved-state rollback](../results/s6/challenge/rollback.csv) cost 362 additional serialized bytes. It was perfect if the rule returned and entirely wrong if the changed rule persisted. A reliable rollback decision needs new evidence. These tests did not solve hidden change.

## E67 | Lifetime cost at equal quality

**Related tasks only.** On 216 matched successes, use the first recorded budget meeting the locked threshold and count source fitting once per seed and family. The learned span took 52.20 ms in total, including 11.31 ms for all six source fits. Fresh aligned synthesis took 66.30 ms and raw synthesis took 57.65 ms. The supplied invariant union took 42.23 ms and the family-specific control 31.51 ms. The span broke even against fresh aligned synthesis after 6–32 task variants in all six streams. It beat direct raw fitting in four of six by the end. It never reached sustained break-even against either supplied-symmetry control. The [break-even table](../results/s6/report/breakeven.csv) orders episodes then encodings alphabetically. Results depend on ordering. Each stream has four independent related target draws represented nine ways.

Median arithmetic proxies per related success were 45,168 operations for the span after acquisition, 186,180 for fresh aligned synthesis and 182,624 for raw fitting. Each acquired span needed another 2,467,440 estimated operations. These are analytical estimates for products and least-squares work. They do not measure actual hardware FLOPs. The first-crossing comparison assumes an externally known budget and omits earlier failed attempts. It cannot establish operational savings.

**Unknown mixture.** The [separate blinded stream](../results/s6/challenge/mixed.csv) charges unsuccessful attempts. Each policy works on the same 648 clean trials in matched shuffled order. The learned policy fits four, checks four, then refits all eight or uses a total of 32 on rejection. The supplied union uses 12 plus four for its check. Fresh methods use 32. Query outcomes never inform the policy. Three timed runs per task, median per task, summed over tasks. The table includes original parameter fitting, prediction on 256 inputs, consistency checks and release of per-task outputs. No unbounded result storage. [Per-seed lifetime totals](../results/s6/report/lifetime.csv) show direct fitting was fastest in each of the six streams.

| Policy | Successes | Target labels | Source labels | Total CPU ms | µs per successful trial |
|---|---:|---:|---:|---:|---:|
| Raw fit | 648 | 20,736 | 0 | **146.18** | 226 |
| Aligned fit | 648 | 20,736 | 0 | 163.28 | 252 |
| Pooled gate | 648 | 17,280 | 0 | 258.01 | 398 |
| Learned gate | 648 | **15,552** | 5,760 | 269.04 | 415 |

The learned gate saved 5,184 target labels while spending 5,760 source labels, giving 21,312 in total. Each paired method additionally has 7,776 available unlabeled landmark pairs across these trials. Direct raw fitting ignores them. A counted label is one task presentation. Evaluation across encodings reuses latent examples. Costs omit measurement of the landmarks themselves, which would worsen alignment economics, and separately time benchmark generation. The two baselines using the invariant templates embody additional designer knowledge. The raw baseline has the same polynomial primitives as the learned method and independently defeats the mixed economic claim.

## E68 | Semantic behavior and language modeling

Under the stop rules, the learned span did not qualify for a new language architecture. We ran the established Transformer B01 and diagonal recurrent A from random initialization using the same training schedule and identical information. The [Stage 5 license and provenance manifest](../stage5/sources.json) covers three English development works (Frankenstein, A Tale of Two Cities, The Adventures of Sherlock Holmes) and three independent files from Flask, Requests and attrs. The training-only BPE, source and token fingerprints and exact training-window separation were checked. The original train split remains Pride and Prejudice and Click. No held-out final scores were read.

Each model had 631,104 parameters, two layers of width 64, 120 updates of 20 × 64 input positions, the same 17 English and three Python windows per batch and AdamW peak learning rate .0003. Each source contributes 40 windows. Smaller next-token loss in nats is better.

| Predictor | English | Python |
|---|---:|---:|
| B01 | 8.0460 | 8.3025 |
| B01 with frequency interpolation | **7.6447** | **7.3808** |
| B01 with longest matched suffix | 7.8853 | 7.5292 |
| A | 8.0737 | 8.3126 |
| A with frequency interpolation | 7.6581 | 7.3880 |
| A with longest matched suffix | 7.9107 | 7.5387 |

The [matched neural budgets](../results/s6/report/matched.csv) interpolate within the measured ranges. At 582.51 product GFLOPs B01 scored 8.0494 / 8.3052, A 8.0737 / 8.3126. At 1.743 elapsed seconds B01 scored 8.0658 / 8.3185, A 8.2745 / 8.4744. At equal inputs, the three B01 mean losses across domains were 8.1907, 8.1630, 8.1690. A scored 8.2184, 8.1926, 8.1684. The frequency and suffix interventions reuse identical weights and add inference work. [Window scores](../results/s6/semantic/scores.csv) preserve every comparison.

**Semantic tests.** The [588 binary prompts](semantic.py) included 448 locally executed programs (original, renamed, reordered, equivalent rewrite, scope, composition and equivalence), 128 direct or transitive relation prompts and 12 small checks grounded in the development sources. The last group consists of three actual comparison predicates with grounded values and three short passages with two questions each. These are diagnostic examples, not a broad natural reasoning benchmark. Downloaded code was treated as text. Only fixed local arithmetic templates were executed. All predictors read the same prompts with zero demonstrations and the same two answer tokens. The truth-generating interpreter is excluded from comparisons.

Every neural condition predicted 1 on every item, giving 50% accuracy. Mean binary losses were .7393 for B01 and .7510 for A, worse than the .6931 tie. The [original frequency and recency controls](../results/s6/semantic/answers.csv) tied on every item because space-prefixed answer tokens and embedded digits were encoded differently. Cache mixtures inherited the neural ratio. In the [post-hoc check](../results/s6/literals/audit.csv), counting individual digit characters gave 49.1% and most-recent digit 50.5%. Whole-literal controls gave 50%. This floor prevents distinguishing latent reasoning competence. No success on execution or semantic understanding follows.

A separate [privileged execution challenge](../results/s6/challenge/programs.csv) compared algebraically refactored functions on numeric behavioral probes. Direct answers, unconstrained fitting and learned projection accepted all refactorings and detected all added cross-terms. All three falsely merged 87.5% of functions with rare exceptions at 32 probes. Median comparison times were 4.95, 182.1 and 53.05 µs respectively, excluding common probe generation. The span added no detection benefit. This comparison uses execution access, so it cannot be ranked against prompt-only neural systems.

## Computational contract and limits

For a row vector z, φ(Dz)U is a shared linear hidden layer on a supplied degree-two lift. Solve source and target regressions in float64 with a least-squares singular-value cutoff of 1e−10, and truncate the source SVD at 1e−8 relative to the leading singular value. Source fitting minimizes squared loss, with the factorization selecting a low-rank basis. Every θ selects one function from this space. Changing U to UQ for an orthogonal Q changes the coordinates of θ by the inverse. Affine input maps compose associatively. The induced map on polynomial coefficients composes by substitution with order reversed for pullbacks. Composing two general quadratic functions can create degree four, outside this grammar. The span is not closed under arbitrary computation. [Identifiability analysis](LIMITS.md) covers quotient, information and rank obstructions.

For d coordinates the feature count p is (d+1)(d+2)/2. For m sources with s examples each, overdetermined dense fitting and thin SVD cost approximately O(msp² + pm²) when m ≤ p. A p × r basis retains r independent real output directions. It costs 8pr bytes in float64. A target readout adds 8r bytes before folding into p coefficients. Landmarks require a separate affine matrix and offset. Projection and target regression take O(npr + nr² + r³) for n support points. Folded prediction uses O(p) feature and readout work plus the decoder per input. Batched inputs, independent source tasks and held-out queries parallelize. Online confidence checks and model switching add dependent decisions. No exhaustive search occurs in fitting. Near-singular landmarks, sparse probes and domain shift can amplify errors, hide exceptional behavior or remove information. The approximate least-squares proxy in [acquire.py](acquire.py) counts leading terms. The tree controls carry a sentinel for unavailable operation estimates.

## Accounting, verification and decision

[Neural registry](../results/s6/report/runs.csv) · [Learning curves](../results/s6/report/curves.csv) · [Inference](../results/s6/semantic/bench.csv) · [GPU measurements](../results/s6/report/meters.csv) · [Regression tests](../results/s6/tests.txt) · [CPU reconstruction](../results/s6/report/replay.csv)

Six FP32 trials on one local RTX 4060 Laptop GPU used 720 updates, 921,600 positions, approximately 3.515 trillion neural training product FLOPs, 12.07 synchronized training seconds and 20.66 summed trial seconds. Both GPU wrappers took 65.31 seconds including initialization, one additional discarded warm-up update, evaluation, export and profiling. Sampled device energy including display activity was 876.65 J over 64.57 seconds. Average GPU utilization was 18.7% during training and 20.8% during semantic evaluation. External expenditure was USD 0.

| Model | Inputs/s | Peak training MB | Parameter bytes | State at 64 | Prefill ms | Decode ms | Batch 16 decode tokens/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| B01 | 102,408 | 273 | 2,524,416 | 65,680 B | 3.35 | 3.88 | 4,828 |
| A | 61,085 | 282 | 2,524,416 | 512 B | 3.08 | 1.56 | 10,929 |

Prefill and decode here are mean per-seed median probability-output times at batch one with 64 positions and 63 cached positions respectively. B01 retains keys and values growing with context. A has fixed internal state. A suffix cache adds a growing explicit token buffer. At batch 16 suffix decoding fell to 3,285 tokens/s for B01 and 4,949 for A. This small laptop measurement is not a scaling forecast.

All 116 tests passed. CPU replay reconstructed all 36 domain scores with maximum absolute loss difference 1.91e−6 nats. The study had no hyperparameter search. Synthesis, verification, ablation, failed launch and control costs are included in the project ledger separately from deployment estimates. Script timers exclude some import, analysis, file management and human review costs. System-wide power and the cost of collecting observations were unavailable. Same-project falsification is not independent sign-off.

**Stop decision.** Reject general promotion of every Stage 6 proposal. Maintain source-free raw fitting as the economic control and paired span transfer as a conditional diagnostic. A future result could change the decision if an independent stream with real calibration costs showed a lower total cost than direct fitting, preserved earlier functions under observable change and improved non-degenerate executable performance. This is untested. No additional architecture, scaling or frozen evaluation is justified.
