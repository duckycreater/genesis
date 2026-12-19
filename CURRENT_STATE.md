# Project Genesis · Stage 2 · 19 December 2026

**Overall INCONCLUSIVE. G1 remains open. No flagship accepted.** Local branch `research/stage2` descends from verified `research/stage1` revision `92ae6c7`. Retain N as a state-tracking probe. Do not scale or integrate it. Prioritize whether reliable finite actions can emerge when output labels hide the internal state.

## Read first

- [Decision packet](stage2/REPORT.md) covers hypotheses, interventions, learning curves, hardware and negative results. [Audit](stage2/AUDIT.md) separates the successful 44-checkpoint evaluation replay from the unresolved Genesis selector and unavailable original archives. [Operator analysis](stage2/OPERATORS.md) contains derivations and prior art.
- [Requirements and gates](REQUIREMENTS.yaml) remain unchanged. The user's pasted request governs execution. The Word document is a technical reference. [Ledger](RESEARCH_LEDGER.md), [operator contract](CONTRACT.md), [data manifest](DATA_MANIFEST.json), [Stage 1 registry](EXPERIMENT_REGISTRY.jsonl), [Stage 2 GPU registry](results/s2/runs.csv), [CPU table fits](results/s2/tables/curves.csv) and [compute ledger](COMPUTE_LEDGER.jsonl) retain provenance. Previous state and historical replay commands are available with `git show 92ae6c7:CURRENT_STATE.md`.
- **Central finding.** Prefix-trained N decoded all 36 S3 transitions for each of three seeds. At length 1,024, raw final accuracy was 17.0%. Replacing the first-layer state with the decoded center at every step raised it to 100%, with 93.6% of entire paths correct. Training used prefix labels. Unsupervised clustering failed. The table certificate applies to lookup. At equal training time on seven other synthetic tasks, B01 led 57.4% to 34.5%. N regressed on both English and code.
- **Resources.** One RTX 4060 Laptop GPU, no external cloud or paid expenditure, no deployment. The research runs used random initialization and local data. No test scoring. The fresh extensions at 64 operations are development examples from seed 962017. The reserved original seed family remains sealed. Shared source cache, ignored checkpoints and the probe environment remain on this machine. [System report](results/environment.json) records installed versions. Use installed Python 3.10.0, PyTorch 2.6.0+cu124, NumPy 1.26.4 and PowerShell 7. Selector probes use Python 3.12.13 and NumPy 2.3.5.

## Section 54 gate review

| Gate | Status |
|---|---|
| G0 | Implemented checks pass. [39 tests](results/s2/checks-with-snap.txt) and [artifact checks](results/s2/verification.txt). Formal independent review outstanding. |
| G1 | **Open.** Two small paired language repeats extend smoke evidence. The stable P0-scale language pilot and formal review remain outstanding. |
| G2 | **Inconclusive.** No joint fair-cost language, composition and retrieval benefit. D2 section 82 and Genesis section 105 remain unconfirmed. |
| G3–G7 | **Blocked by earlier gates.** No scaling, main training, deployment, release or rank claim. |

## Reproduce in PowerShell

Run from E:\GENE. The original cache and exact local Stage 1 checkpoints are required for hash-checked replay. A source checkout alone lacks them. Checkpoint hashes are recorded. A newly trained model must be tracked separately. Unavailable original Genesis and D2 archives prevent running those suites. Do not substitute the public example reconstructions for original code.

```powershell
git rev-parse HEAD
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
python -m pytest -q test_core.py test_probes.py stage2/test_stage2.py --tb=short
python -m stage2.verify results/s2
```

For a separate rerun, the wrapper takes a new subdirectory name below results/s2. Use one GPU training job at a time. Inspect each exit code before continuing. The selector reads the existing reconstruction under results/stream. The remaining probes operate on Stage 1 checkpoints or sibling directories of this new run.

```powershell
$tag = 'repeat-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
$dest = "results/s2/$tag"
New-Item -ItemType Directory -Path $dest
./stage2/run.ps1 "$tag/replay" replay
New-Item -ItemType Directory -Path "$dest/selector2"
.probe/Scripts/python -m stage2.selector "$dest/selector2"
./stage2/run.ps1 "$tag/horizon2" horizon
python -m stage2.decode "$dest/extract"
python -m stage2.consolidate "$dest/consolidate"
./stage2/run.ps1 "$tag/pilot" study pilot
# Apply the stop criteria in stage2/panel.json before the full panel.
./stage2/run.ps1 "$tag/mixed" study mixed
python -m stage2.dictionary "$dest/table-pilot" pilot
python -m stage2.dictionary "$dest/tables"
python -m stage2.intervene "$dest/context" context
python -m stage2.intervene "$dest/binding" binding
./stage2/run.ps1 "$tag/language" study lm
python -m stage2.representation "$dest/readout"
python -m stage2.results lm $dest
python -m stage2.verify $dest
```

[Study protocol](stage2/panel.json) and [trainer](stage2/study.py) define the panel and follow-ups. Stage 2 raw trial JSON carries the Git revision observed at trial start. Wrapper JSON records the revision at exit. Other diagnostics were committed during some sweeps. The paired trainer entered at `f3f20e6`, the language interventions at `32e8b1e`, the state replacement at `93ad58b`, and the checked data bundle at `9e9347e`. Timing and hash values of regenerated files can vary. Compare metrics and logged configurations.

## Next decision

Test finite-state recovery with aliased output labels, more latent states than answers, hidden initial conditions and fresh held-out compositions. Include unrestricted and stochastic controls with identical information and count extraction overhead. Require evidence on unseen grammars and stable multi-source language and code before revisiting generality. Keep the earlier FP32 gradient failures, step-zero dtype failure, initial CPU broadcast error and selector mismatch in the record. No independent reviewer has signed off.
