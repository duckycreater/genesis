# Project Genesis · Stage 3 decision packet

19 December 2026 · **INCONCLUSIVE · G1 open · No promotion**

**Keep predictive state equivalence as a diagnostic. Do not scale these candidates.** The most important finding is that a shared state decoder can miss a computation that uses a different code between endpoints. All six frozen reflection models revealed an exact alternating representation after a small, post-hoc search. The result depends on supervised training. On a broader binary task, a passive observation table matched every exact neural extraction without using a network. On language, learned addressing provided little benefit over uniform aggregation.

[State recovery audit and binary experiments](AUDIT.md) · [Formulations, limits and prior art](MECHANISMS.md) · [Reproduction and canonical gates](../CURRENT_STATE.md) · [Raw trial registry](../results/s3/summary2/runs.csv) · [Resource ledger](../COMPUTE_LEDGER.jsonl)

## 1. What changed since Stage 2

- Original extraction replicated using direct vector reflections and an independent permutation oracle. Every corrected prefix-model state was right, with 41 downstream errors across 37 of 576 trajectories. Average final accuracy was 100%, complete path accuracy 93.6%.
- Conventional clustering often captured the last token. Removing its mean contribution and selecting among 2–12 clusters by silhouette produced six endpoint classes in every model. Three untrained controls selected 11–12 clusters with adjusted Rand index near zero.
- Terminal-only models appeared inconsistent under a one-step decoder. All passed every two-step test. A class for each distinct row of next-cluster responses recovered all intermediate partitions up to relabeling. All 18 fits across six models and three calibration sizes passed all 252 two-step cells including initialization. No answer labels, head predictions or analytical transitions entered this new fit. The weights had learned from labeled programs. A two-phase hypothesis was supplied after inspecting the results.
- With only binary observations, a passive predictive partition recovered 15 of 24 hidden systems at depth 12. An active L* control using an exact equivalence oracle recovered all 24. The information budgets differ. For a delayed event, random validation gave perfect scores to a one-state model missing 15 states. A counterexample exposed the error.
- A 3,489-parameter GRU plus extraction recovered all six reversible systems of sizes 6 and 16. Direct observation fitting did the same. Extra predicted observations increased the 16-state allocation to 217 classes on average and left only one exact run of three. On many-to-one transitions extraction decreased accuracy. These results argue against using unverified model extrapolations to construct a computational library.

## 2. Early English and code pilots

[Protocol](panel.json) · [Model implementation](memory.py) · [Training code](study.py) · [All checkpoints](../results/s3/summary2/curves.csv) · [Matched comparisons](../results/s3/summary2/matched.csv).

One 20-update pilot per model at seed 397 preceded the three 120-update paired runs. No pilot met both exclusion conditions. The natural-data runs preceded the joint structural sweep. Seeds 401, 409, 419, context 64, batch 20 with 17 English and 3 code windows, 8,192-token training-only BPE, width 64 and two layers. All weights initialized randomly. Same [manifest](../DATA_MANIFEST.json), 40 dev windows per domain and the Stage 1 AdamW schedule peaking at .0003. One held-out document or file per domain. No test scoring, pretrained components or external teacher.

B01 is the causal Transformer comparator. A uses positive diagonal recurrence. Delay adds a gated one-position delay to the current value. Soft and Hard learn eight addresses per layer and accumulate values under the **preceding** address. Soft uses distributions, Hard uses one-hot routing with a straight-through derivative. The query is the current address. Both normalize by one plus accumulated mass. Feed-forward widths compensate for projection size. The 630,976–631,232 parameter range is within 0.05%. Width adjustment changes where capacity resides.

Loss in nats per token, lower is better. Full-input columns show mean ± sample SD across seeds. Other columns give paired domain means in English / code order.

| Model | 51,200 inputs | English at 153,600 | Code at 153,600 | 581.21 product GFLOPs | 0.938 s after initial validation |
|---|---|---:|---:|---|---|
| B01 | 8.493 / 8.649 | 8.065 ± .028 | 8.289 ± .035 | 8.069 / 8.293 | 8.140 / 8.352 |
| A | 8.514 / 8.663 | 8.088 ± .012 | 8.304 ± .017 | 8.089 / 8.304 | 8.376 / 8.547 |
| Delay | 8.600 / 8.732 | 8.126 ± .006 | 8.328 ± .021 | 8.126 / 8.328 | 8.136 / 8.337 |
| Soft | 8.564 / 8.711 | 8.102 ± .010 | 8.319 ± .003 | 8.104 / 8.320 | 8.158 / 8.366 |
| Hard | 8.571 / 8.717 | 8.106 ± .009 | 8.322 ± .003 | 8.107 / 8.323 | 8.173 / 8.379 |

B01 led both domains at equal inputs and estimated arithmetic work. Delay finished more updates within the short time comparison. Its small interpolated advantage at that budget is sensitive to timing and the schedule. It has a three-position receptive field. G1 needs substantially stronger evidence than these short runs.

![Mean and individual development trajectories](../results/s3/summary2/curves.png)

### Is the learned memory used?

[Context interventions](../results/s3/probes/context.csv) evaluate the next token at positions 31, 47 and 63 in each development window. Columns average the two domains and seeds. Restricted [identity readouts](../results/s3/probes/lag.csv) are ridge classifiers fit to 320 training crops and scored on occurrences of the 32 most frequent training tokens. Majority accuracy is about 11–12%. These are decodability tests on a subset, independent of whole-vocabulary language loss.

| Model | Full loss | Last eight | Current token only | Current identity | Lag 1 | Lag 8 | Lag 32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| B01 | 8.168 | 8.176 | 8.280 | 69.9% | 25.3% | 21.1% | 19.8% |
| A | 8.190 | 8.199 | 8.235 | 46.1% | 32.8% | 22.6% | 20.7% |
| Delay | 8.223 | 8.223 | 8.224 | 100% | 67.4% | 13.1% | 11.8% |
| Soft | 8.208 | 8.210 | 8.212 | 100% | 19.3% | 13.1% | 14.0% |
| Hard | 8.212 | 8.213 | 8.216 | 100% | 19.3% | 13.3% | 13.1% |

When the next token occurred earlier but was absent from the last eight inputs, full history versus the current input improved B01 by .188 nats and Hard by .008. Reversing earlier tokens changed B01's overall mean by under .001 nats. These statistics favor broader context use but offer weak evidence of order-sensitive reasoning. Lagged identity could also reflect correlated tokens.

[Replacing all write and read addresses by uniform weights](../results/s3/probes/effects.csv) changed Hard English/code from 8.1058/8.3224 to 8.1057/8.3223. Removing the read contribution gave 8.1110/8.3257. Soft showed similarly small effects. The learned addresses made little difference to next-token loss. In Hard's second layer one address won 80% of tokens on average, with effective address count 1.96 of eight by exponentiated entropy. First-layer use was broader at 7.44. [Occupancy data](../results/s3/probes/routing.csv) count argmax wins, including for Soft where all probabilities remain positive. Strong present-token identity, weak delayed readout and small context benefits point to a retrieval limitation. They do not isolate optimization, capacity and data scale completely.

## 3. Structural development and sample efficiency

One shared model per seed learned eight [grammars](structural.py). Each sequence has a task token, 14 instructions or key/value tokens and a query. Width 48, depth 2, 66,192–66,384 parameters, 128 sequences per update, 16 per family, 320 updates, learning rate .001, terminal supervision only. Each family has 256 distinct ordinary and 256 shifted dev cases. Exact dev programs were excluded from training. All model pairs saw identical streams within each seed. The regular and shifted binding tasks test associative retrieval and writes. Graph inputs update directed edges and require a two-hop traversal. Final columns are mean accuracy percent at 655,360 total inputs.

| Task and structural shift | B01 | A | Delay | Soft | Hard ± SD |
|---|---:|---:|---:|---:|---:|
| Recall the first of seven distinct keys | 28.0 | 35.2 | 20.7 | 40.2 | 76.6 ± 10.4 |
| Binding with no rewrite of the requested key | 32.4 | 39.3 | 23.8 | 43.1 | 82.2 ± 2.2 |
| Graph with unchanged queried edge | 49.0 | 47.5 | 43.0 | 47.4 | 46.5 ± 0.0 |
| Overwrite and ±1 updates | 70.4 | 49.1 | 85.2 | 34.0 | 38.7 ± 6.2 |
| Branch on register value | 46.4 | 35.5 | 44.0 | 30.9 | 26.4 ± 6.6 |
| Saturating count | 86.8 | 81.6 | 20.6 | 89.8 | 84.5 ± 5.0 |
| Continuous filter with four output bins | 85.7 | 83.3 | 50.5 | 50.7 | 51.2 ± 1.4 |
| Different postfix tree, arithmetic mod 4 | 28.5 | 27.3 | 26.2 | 22.1 | 25.7 ± 5.2 |

Overwrite, branch, count and filter force the adjacent operation pair (1,2) excluded from training. Uniform legal-answer guessing is 25% except count at 16.7%. [Empirical majority baselines](../results/s3/check/chance.csv) account for imbalance. Nesting is near chance. For graphs, self-loops and revisiting the queried key make simple strategies competitive. A score near 50% does not establish learned traversal.

| Mean over eight shifted tasks | Full inputs | 237.06 GFLOPs | 2.180 training seconds | 2.295 s after initial validation |
|---|---:|---:|---:|---:|
| B01 | 53.40 ± 1.22 | 53.16 | 50.44 | 50.24 ± .70 |
| A | 49.87 ± 1.96 | 49.75 | 41.42 | 41.57 ± .44 |
| Delay | 39.24 ± 1.92 | 39.24 | 39.23 | 39.24 ± 1.49 |
| Soft | 44.78 ± .89 | 44.35 | 40.72 | 40.67 ± .60 |
| Hard | 53.96 ± .97 | 53.73 | 51.03 | 50.95 ± 2.42 |

Hard minus B01 at matched elapsed time was +3.86, −1.50 and −0.23 points. The small mean gain depends on seed 401. Comparisons are exploratory and reuse a single dev sample per task. Seven hundredths of a second can materially change progress in a tiny run. Do not infer a scaling law.

**Thresholds.** Hard first reached 70% first-key recall at 163,840 and 491,520 total input positions in seeds 401 and 419. Seed 409 stayed below through 655,360. No B01 seed reached the threshold. These are observed checkpoint bounds and a right-censored miss, not precise sample requirements. Full curves include quarter and half budgets. Different tasks reverse the ordering.

### Falsifying general-purpose retrieval

- Hard recall fell from 76.6% to 28.3% when read addresses were shifted cyclically while write addresses were unchanged. Routing matters here. On ordinary binding with a guaranteed new write, Hard scored 50.9%, B01 58.2%, Delay 62.5%. Replacing Hard's average by the latest matching address value raised it to 73.3% but lowered shifted binding from 82.2% to 61.6% and shifted counting from 84.5% to 22.5%. The intervention changes both read content and gain. Its quadratic diagnostic implementation is excluded from any serving claim.
- On [fresh examples](../results/s3/stress/transfer.csv), task-tag exchange left Hard's first-key recall near 75%. Reassigning the keys and queries consistently to unseen input IDs reduced it to 30.5%. An exact last-write dictionary using the known key/value grammar achieved 100% on these small retrieval tasks. Even an unweighted modal value per key is perfect when that key was written once. The neural memory learned useful address matches within a familiar vocabulary. It failed the stronger token-renaming test.
- Mean first-layer Hard occupancy across mixed task panels was only 1.96 effective addresses per panel, with 5.54 of eight addresses unused on average. Counting a panel separately can mark addresses used elsewhere as inactive. This is strong specialization. Exact causal step equivalence does not prevent collisions.

## 4. Cases where permanent compression hurts

[Diagnostic data](../results/s3/stress/belief.csv) use three seeds. A binary latent process flips with probability .08 and observations flip with probability .24. The estimator uses lag correlations from 512 streams of length 128, with no hidden training labels. Each seed evaluates 1,024 new streams. State count and the symmetric family are supplied. The two-state model serves as a controlled uncertainty test.

| Filtering policy | Squared probability error | Accuracy | Fraction rounded |
|---|---:|---:|---:|
| Known-parameter posterior | .13078 | 81.51% | 0% |
| Fitted posterior | .13102 | 81.51% | 0% |
| Project at confidence ≥.90 | .13784 | 80.78% | 45.9% |
| Always project | .48691 | 51.31% | 100% |

The first hard decision can dominate later observations because the estimated persistence outweighs ambiguous evidence. In a separate noiseless analog process z′=.975z+.2u with Gaussian drive, a two-coefficient least-squares fit gave negligible free-running error. Repeated projection to 8, 32 and 128 evenly spaced levels on [−4,4] gave MSE 1.0015, .0966 and .0058. This is a counterexample to a universal small codebook. The model class and analog training states are supplied in this diagnostic.

## 5. Hardware and full costs

RTX 4060 Laptop GPU, FP32 without TF32. Throughput uses synchronized training steps including optimizer, address learning, lookup and routing. Wall includes setup, validation, checkpoint writes and inference timing within a trial. Peak covers PyTorch allocations through training and validation. Prefill and one-token decode from a fixed prefix use batch one, 20 warm-ups, 100 measurements. Each entry averages per-run statistics. Decode rate is the mean of reciprocal median latencies.

| Language model | Train s | Wall s | Train inputs/s | Peak MiB | Prefill ms | Decode median / p95 ms | Decode tokens/s |
|---|---:|---:|---:|---:|---|---:|
| B01 | 1.180 | 3.176 | 130,767 | 285.4 | 2.835 | 3.565 / 4.787 | 281 |
| A | 1.942 | 2.759 | 79,208 | 289.2 | 2.901 | 1.600 / 2.107 | 625 |
| Delay | .926 | 1.520 | 165,908 | 275.5 | 1.546 | 1.486 / 2.328 | 673 |
| Soft | 1.097 | 1.801 | 140,147 | 284.8 | 2.011 | 1.891 / 2.282 | 529 |
| Hard | 1.146 | 1.890 | 134,133 | 290.3 | 2.143 | 2.143 / 2.949 | 467 |

B01 ran first in each process and its first trial absorbed nearly three seconds of cold startup. There is **no common cold-start checkpoint interval**. The matched elapsed comparison starts after each initial evaluation, includes later validation and intervening saves and stops before the last save. No step omits memory discovery or lookup. Training-only comparisons exclude validation and saves. Curves interpolate between observed checkpoints without extrapolation at the smallest final budget. Fixed-step schedules can favor faster models. Group-level data preparation and startup are in wrapper durations. Final quality at a common cold-start deadline remains unmeasured.

On mixed programs B01 and Hard averaged 212,686 and 224,487 training inputs/s, peaks of 97.9 and 106.1 MiB and 268 and 479 decode tokens/s. Clipping affected 91–98% of mixed updates across models, compared with under 1% on language. No matched tuning sweep. Fixed-cache throughput cannot establish sustained generation quality or deployment cost.

[Microbenchmarks](../results/s3/bench/timing.csv) used the seed-401 language mixer at batch 20 and length 64. Hard's dense prefix kernel took .430 ms versus 39.13 ms through the Python serial fallback including masks. The normal wrapper took .539 ms. One projection for all features took .057 ms versus .107 ms for separate projections. Soft routing took .034 ms and Hard .108 ms. Hard cumulative sum took .027 ms with time second, .034 ms with time last already contiguous and .076 ms including moves both ways. A 20 × 64 × 8 × 65 FP32 write tensor occupies 2,662,400 bytes. This is an allocation estimate. Hardware DRAM traffic and retired FLOPs were not available. Graph capture passed for both dense routines with the eager backend. Triton was absent and no optimizing GPU compilation claim follows.

[Meter records](../results/s3/summary2/meters.csv) cover 127.27 wrapper seconds and 125.85 sampled seconds including benchmarks, about 2.63 kJ of GPU energy including display activity. Mean utilization was 27.7% during language and 31.3% during the mixed sweep. One truncated final language sample contained a timestamp only. The initial report failed and the rerun excluded just that sample. The original log is intact.

Across 35 GPU fits, 6,700 updates, 12,262,400 input positions, 3,046,400 targets, 65.91 synchronized training seconds and about 12.863 trillion estimated product FLOPs. The proxy counts dense products, attention or scan work, address products and the tied output projection with approximate backward cost. It omits pointwise operations, optimizer arithmetic and traffic. CPU jobs, binary fits, pilots, failed reporting and checks are recorded separately in the [compute ledger](../COMPUTE_LEDGER.jsonl). Concurrent CPU work, startup, preparation, manual analysis, full system electricity and test energy were not all separately metered. External cloud expenditure was USD 0.

## 6. Research decision

**Retain** the passive predictive partition and the exact counterexample control. **Keep Hard as a recall diagnostic** and Delay as a local speed control. **Reject general promotion** of Soft, Hard, Delay, compulsory quantization and the Stage 2 reflection family. No mechanism establishes a novel computational paradigm. The most useful remaining question is whether a model can learn what to retain, overwrite or leave uncertain when symbol identities change. A decisive next test would require fresh key alphabets, write conflicts and uncertain observations in the same episodes, comparison to exact retrieval and posterior controls, and paired language evidence at equal elapsed time. There is no authorization for scaling or release.
