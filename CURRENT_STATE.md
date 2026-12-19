# Project Genesis | Stage 5 | 19 December 2026

**INCONCLUSIVE. G1 OPEN. No promoted architecture.** Local branch `research/stage5` from `research/stage4` at `b8b0cb5`. The current pasted research request governs execution. V4.0 section 54 remains the acceptance system. Original Genesis and D2 archives remain unavailable. No paid resources, external weights, publishing, scaling or frozen evaluation. External spend remains USD 0.

## Decision and next actions

[Decision packet](stage5/REPORT.md) · [Protocol](stage5/PLAN.md) · [Post-inspection challenges](stage5/CHALLENGE.md) · [Literature and novelty](stage5/REVIEW.md) · [Mathematical contracts](stage5/CONTRACT.md) · [Research decisions](RESEARCH_LEDGER.md)

1. Retain bounded program induction and internal graph extraction as diagnostics. Reject general promotion. Internal graph reuse solved related tasks after 16 examples, failed under reversed coordinates and cost more on first use. Simple frequency prediction beat suffix grouping on aggregate text and code loss. Unsignaled drift made confident repair unsafe.
2. The most decisive next experiment is a locked task stream with hidden coordinate changes, held-out compositions, absent rules and fresh code scopes. Compare one identical grammar with no prior, a frozen library and an adaptive library. Include all acquisition and verification costs and old-task retention. No results for that prospective experiment exist.
3. Keep prior evidence and all failures. Use a new output directory per rerun. Continue to reserve frozen sets for canonical promotion. No large training run is recommended.

| Section 54 | Status |
|---|---|
| G0 | Implemented checks PASS. [93 regression tests](results/s5/tests.txt) and [135 score replays](results/s5/report/replay.csv). Independent review outstanding. |
| G1 | OPEN / INCONCLUSIVE. No qualifying stable P0 candidate, complete candidate overfit record or formal independent review. |
| G2 | INCONCLUSIVE. No general sample and cost advantage with language guardrails. D2 section 82 and Genesis section 105 remain unconfirmed. |
| G3–G7 | BLOCKED by earlier gates. |

## Canonical records

[Requirements](REQUIREMENTS.yaml) · [Original contract](CONTRACT.md) · [Original data](DATA_MANIFEST.json) · [Stage 5 data](stage5/sources.json) · [Compute ledger](COMPUTE_LEDGER.jsonl)

The original per-stage experiment registries remain [Stage 1](EXPERIMENT_REGISTRY.jsonl), [Stage 2](results/s2/runs.csv), [Stage 3](results/s3/summary2/runs.csv), [Stage 4](results/s4/report/runs.csv). [Stage 5 neural registry](results/s5/report/runs.csv), [curves](results/s5/report/curves.csv), [matched comparisons](results/s5/report/matched.csv) and [GPU meters](results/s5/report/meters.csv) share seed and trial identifiers. The [decision packet](stage5/REPORT.md) links each CPU experiment and control to its raw results. Previous instructions remain available via `git show b8b0cb5:CURRENT_STATE.md` and earlier revisions named there.

## Reproduction in PowerShell 7

Run from E:\GENE with the [recorded Windows environment](results/environment.json), Python 3.10, PyTorch 2.6.0+cu124, NumPy 1.26.4, scikit-learn 1.3.2, tokenizers, SciPy, pandas, threadpoolctl and Matplotlib. Reuse the pinned training-only BPE and original train/dev cache. The corpus helper checks existing content and fetches missing public development sources by URL. It fails on drift. Local .pt optimizer files and raw source cache remain excluded. The 15 versioned .npz files are sufficient with the data and associated JSON to reconstruct neural predictions.

```powershell
git rev-parse HEAD
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest -q test_core.py test_probes.py stage2/test_stage2.py stage3/test_stage3.py stage4/test_stage4.py stage5/test_stage5.py --tb=short
python -m stage5.corpus
python -m stage5.report "results/s5/check-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
```

To repeat all experiments in a separate directory use these commands in order. Check each exit status before proceeding. GPU wrappers run sequentially. The scripts never require a frozen score.

```powershell
$tag='repeat-'+(Get-Date -Format 'yyyyMMdd-HHmmss')
$out="results/s5/$tag"
New-Item -ItemType Directory -Path $out
./stage5/run.ps1 "$tag/language" fit lm
./stage5/run.ps1 "$tag/text" text
./stage5/run.ps1 "$tag/neural" fit struct
python -m stage5.paths "$out/paths"
python -m stage5.fold "$out/fold"
python -m stage5.reuse "$out/reuse"
python -m stage5.belief "$out/belief"
python -m stage5.economy "$out/economy"
python -m stage5.challenge "$out/challenge"
python -m stage5.report "$out/report"
```

Timing and GPU energy vary with load. The original path search overlapped part of neural training. The original full-run data identifiers are in the neural registry and raw files. The final report reads the original GPU meters as well as the CPU experiment tables to produce its figure.
