# State recovery audit

19 December 2026 · Base revision `d11e0e1` · All observations are development evidence.

**The six-class result reproduces. Its interpretation changes.** A single shared code for every position masks a different intermediate representation in the terminal-only networks. Two alternating partitions recover the action without reading the prediction head during fitting. This result still depends on task-trained weights, a chosen boundary and a small clustering search.

## Independent reconstruction

[Audit code](audit.py) verified the six local checkpoint digests, used no Stage 2 extraction routines, reapplied each Householder operation as two successive vector reflections and compared the resulting first-layer states to the PyTorch implementation. An independent oracle permuted three coordinates directly. I replayed the 192 length-four development prefixes with the original extension stream through 1,024. The audit shares the source generator, model definitions and checkpoints. It provides an independent implementation check within this project. Independent external replication remains outstanding.

| Supervision and seed | One-step cells / 36 | Correct first steps from zero / 6 | Last answer correct | Exact paths | Wrong answers across 196,608 positions |
|---|---:|---:|---:|---:|---:|
| Prefix 19 | 36 | 6 | 100% | 96.88% | 6 |
| Prefix 43 | 36 | 6 | 100% | 100% | 0 |
| Prefix 71 | 36 | 6 | 100% | 83.85% | 35 |
| Terminal 19 | 0 | 0 | 30.21% | 0% | 142,453 |
| Terminal 43 | 35 | 1 | 27.60% | 0% | 146,867 |
| Terminal 71 | 1 | 1 | 17.19% | 0% | 164,007 |

[Raw actions and scores](../results/s3/audit/audit.csv) · [Every prefix-model error](../results/s3/audit/errors.csv). For prefix training, all 589,824 corrected first-layer state labels were right. The unmodified residual and second block plus head disagreed at 41 positions across 37 sequences. All 576 endpoints were correct. The first errors occurred at position 54 or later. Correct first-layer lookup therefore certifies neither the entire downstream trajectory nor the uncorrected network. Which downstream subcomponent causes each error remains unresolved.

### What information entered the calculation?

- Stage 2 class means originally used gold classes or the network's own final predictions. The two assignments were identical on all 1,104 distinct training programs per network. This is a powerful form of task supervision. The original extraction assumed the six answer coordinates, token alphabet and boundary. Analytical transitions were unnecessary for fitting but essential to check all cells.
- Grouping endpoints by the network's six predicted **next** responses also yielded six perfect classes for each prefix seed. Terminal-only seeds produced 41, 55 and 197 signatures. Supervision of endpoints alone can make a one-step continuation outside the trained phase unreliable.
- A seventh, previously unused input ID had no identifiable meaning. Giving that same input each possible operation as a counterfactual meaning scored exactly one-sixth on average. This average follows by symmetry because there is one matching target per source across the six meanings. It measures non-identifiability. Only sequences of familiar operations were recovered. No zero-shot inference of arbitrary new operation semantics has been demonstrated.
- Relabeling every recovered class and conjugating the transition table leaves all behavior unchanged. Even a perfect realization admits redundant duplicated internal states. The binary alias example below has 32 generative states and only two distinguishable classes. State semantics and minimal behavior are separate questions.

## Why clustering failed

[Quantization results](../results/s3/audit/quantization.csv) use 20 single-start k-means++ fits per condition with K=6. Adjusted Rand index (ARI) compares partitions independently of their names. The original Stage 2 cosine clustering had a different initialization and update rule. It failed in all 60 prefix trials.

| Prefix seed | Raw ARI to answer | Raw ARI to last input | Raw exact actions | Exact after removing last-input mean |
|---|---:|---:|---:|---:|
| 19 | .048 | .820 | 0/20 | 15/20 |
| 43 | .851 | .036 | 7/20 | 20/20 |
| 71 | .002 | .922 | 0/20 | 15/20 |

On seed 71 the raw k-means partition explained more variation than the answer partition. Residual sum of squares divided by total sum of squares was .620 versus .737. Minimizing geometric distortion can reward token identity. Removing last-input means before clustering raised answer ARI to .944, 1.000 and .944, respectively. The decoder still used raw state means. Single-start instability remained, even when a good partition existed.

[Silhouette selection](../results/s3/phase/selection.csv) used eight initializations per K between 2 and 12. After residualization all six runs chose K=6 and recovered endpoint classes exactly. Raw selection also chose six on two prefix models whose partitions tracked the last token. Getting the count right is insufficient. [Untrained controls](../results/s3/check/null.csv) selected 11, 12 and 12 centers and had ARI close to zero. The column named k in this control file counts intermediate successor rows. The centers column counts endpoint clusters.

## A different code between endpoints

The [span sweep](../results/s3/phase/phase.csv) started at each class center and applied every word of each length before decoding once. All terminal-only seeds were exact at spans 2, 4 and 6. Seed 19 failed every word at spans 1, 3 and 5. Seed 71 scored 2.78%, 0% and 3.57% at those spans. Each of the six networks also got all 36 two-token starts from zero right. The difference between success at even spans and failure at odd spans motivated a post-hoc two-phase partition.

[Second extraction](odd.py) reads only frozen first-layer parameters and training input IDs. It removes token means, selects endpoint clusters and assigns intermediate classes by equal vectors of next-cluster responses. The [formulation](MECHANISMS.md) explains the construction. No predictions, gold states, oracle matrix or given K enter the fit. Only after fitting are endpoint names assigned by the training majority for scoring. ARI checks the unnamed intermediate partition.

- [All 18 fits](../results/s3/odd/odd.csv), using nested subsets of 96, 384 or 1,104 rows from each of six checkpoints, found six endpoint and six intermediate classes. Each passed 252/252 two-step cells, including the zero start. Every even state was correct on 512 additional generated sequences of length 1,024, and odd positions had ARI 1.0. These subsets are calibration samples from models trained on all 1,104 rows. They do not estimate the training data requirement.
- The full fits spent roughly .50–.61 seconds each on clustering and successor construction once the training states were available. Batched lookup of 512 × 1,024 transitions took .011–.016 seconds on CPU. The [entire job](../results/s3/odd/meta.json) includes loading and state generation. These measurements exclude the original neural training, accounted for in Stage 1.
- The first block had already been trained on output labels. This diagnostic selected the phase length using prior evidence. It neither inferred arbitrary latent structure from raw language nor demonstrated an automatically discovered hierarchy. The table gives no unique names for hidden states. In particular, the two position-dependent codes need not align geometrically.

## Generalization beyond the six-state source

[Passive and active baselines](discovery.py) observed binary outputs only. Each trial generated a new binary-input deterministic process. Passive training provided the result of **every** string through a maximum depth, including the empty string. Test lengths were 128 on 512 random programs. A separate product search checked equivalence on all reachable strings. Random programs alone missed the delayed event. An active L* control could ask membership questions and receive exact counterexamples. It therefore had access to strictly stronger information.

| Generator | Exact passive fits at depth 6 | Depth 9 | Depth 12 | Minimal classes | Mean active membership queries |
|---|---:|---:|---:|---:|---:|
| Cycle plus permutation, 6 | 2/3 | 3/3 | 3/3 | 6 | 29.7 |
| Cycle plus permutation, 16 | 0/3 | 3/3 | 3/3 | 16 | 144 |
| Cycle plus permutation, 32 | 0/3 | 0/3 | 3/3 | 32 | 355 |
| Cycle plus permutation, 64 | 0/3 | 0/3 | 3/3 | 64 | 851 |
| Cycle plus many-to-one map, 16 | 0/3 | 0/3 | 0/3 | 16 | 135 |
| Cycle plus many-to-one map, 32 | 0/3 | 0/3 | 0/3 | 32 | 411 |
| Delayed event, 16 | 0/3 | 0/3 | 0/3 | 16 | 271 |
| Aliased cycle, 32 | 3/3 | 3/3 | 3/3 | 2 | 5 |

[Per-seed records](../results/s3/discovery/study.csv). Active learning was exact in 24/24. It averaged 275 distinct membership calls plus equivalence queries. Passive budgets were 127, 1,023 and 8,191 observations. Fixed current-output or one-step signatures recovered only the aliased cycles. The adaptive rule reached 15/24 exact fits at the largest budget despite 97.8% average final accuracy. The deterministic delayed and alias systems are repeated controls across seeds. They are not independent machine draws. The delayed machine needs 15 consecutive zero symbols. The one-state solution replayed every training output, but failed on that witness. At depth 12 the selected passive method averaged .106 s to fit and .0011 s to evaluate the random batch. Oracle access costs cannot be compared to passive access by counting elapsed seconds alone.

[Noisy trees](../results/s3/stress/noise.csv) with 5% output flips inflated 32-state cycle systems to 459 allocated classes on average and reduced exact fits from 3/3 to 0/3. Some spurious states may be unreachable. Exact output equivalence does not imply a minimal allocation. Incomplete edges and inconsistent merges are logged.

### Does the neural predictor add information?

A [3,489-parameter GRU](binary.py) was initialized randomly and trained to predict binary observations using action IDs only. It receives no latent state count, internal transition labels or six-way output basis. The binary observation channel, reset and action alphabet are supplied. Full-batch Adam, learning rate .01, equal loss weight per depth and a 32-unit hidden layer. An 80-update pilot preceded 400 updates on each depth-nine tree. The three seeds pair generator and network randomness. All 12 full fits had zero training classification errors.

| Family | Native per-step accuracy | After extraction | Native exact path | Extracted exact path | Certified fits |
|---|---:|---:|---:|---:|---:|
| Reversible 6 | 69.5% | 100% | 15.4% | 100% | 3/3 |
| Reversible 16 | 55.3% | 100% | 0% | 100% | 3/3 |
| Erase 16 | 86.4% | 77.9% | 23.8% | 19.7% | 0/3 |
| Delay 16 | 100% | 100% | 100% | 100% | 0/3 |

[Weights and curves](../results/s3/binary) · [Extrapolation check](../results/s3/extra/extra.csv). The fitted tree bits equaled the direct observations exactly, so the same passive algorithm gave the same result without the GRU. Adding neural guesses out to depth 12 grew the 16-state reversible models to 216.7 classes on average. One of three remained exact, compared with three of three using genuine depth-12 observations. This falsifies a general benefit from filling in missing observations with model predictions.

Inference on one CPU batch took about 24 ms through the GRU or 1.1 ms for table evaluation after roughly 12 ms of extraction. Training the GRU cost another 1.25–3.87 seconds per fit. Table evaluation includes accuracy computation. Direct observation fitting was already sufficient on the successful cases. This is evidence for a useful abstraction test, with no demonstrated need for an additional neural teacher.
