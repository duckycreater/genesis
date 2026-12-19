# Project Genesis | Stage 4 | 19 December 2026

**INCONCLUSIVE. G1 remains open. No architecture promoted.** Local branch `research/stage4` began at `research/stage3` revision `0fe1264`. Section 54 of the V4.0 reference remains the gate definition. The pasted Stage 4 request governs this investigation. All prior experiments remain intact. See `git show 0fe1264:CURRENT_STATE.md` for the preceding state.

## Decision and next actions

[Decision packet and challenge analysis](stage4/REPORT.md) · [Stage 1–3 synthesis, research review and candidate dispositions](stage4/SCREEN.md) · [Operator contracts](stage4/CONTRACT.md) · [Development panel](stage4/panel.json) · [Exploratory follow-up](stage4/FOLLOWUP.md) · [Decision history](RESEARCH_LEDGER.md)

1. Keep the Transformer B01 and recurrent A as broad controls. Retain Follow as a simple retrieval probe, Role for the effect of removing token content from routing, and Uniform for language speed. Reject a general architecture claim. Removing recall and binding from the shifted tasks reverses the apparent advantage. No evidence warrants combining the mechanisms or scaling them.
2. Next test whether partial evidence identifies an unfamiliar binding rule. Change names and layout jointly, include conflicting evidence and rules outside the candidate set, and measure abstention, prediction loss, examples and update time. Compare explicit lookup, delta memory, a finite rule library, Follow and B01. Reserve naturally occurring nested code scopes for development transfer. This is a proposal. No score has been recorded for this joint test.
3. Keep frozen evaluations sealed. No scaling, release, publication or cloud spending. All 56 Stage 4 trials began from random weights on the local laptop. External cloud spend remains USD 0. The original Genesis and D2 archives remain unavailable.

| Section 54 gate | Evidence |
|---|---|
| G0 | Implemented checks PASS. [73 tests](results/s4/tests.txt) and [448 CPU score checks](results/s4/report/replay.csv) passed. Formal independent review is outstanding. |
| G1 | OPEN / INCONCLUSIVE. Short three-seed development runs and numerical checks are available. Stable P0-scale training, documented tiny-set overfit evidence for the candidate and independent review remain outstanding. |
| G2 | INCONCLUSIVE. No joint language, code, composition and recall gain. D2 section 82 and Genesis section 105 remain unconfirmed. |
| G3–G7 | BLOCKED by earlier gates. |

## Canonical records

[Requirements](REQUIREMENTS.yaml) · [Original contract](CONTRACT.md) · [Source manifest](DATA_MANIFEST.json) · [Compute ledger](COMPUTE_LEDGER.jsonl) · Experiment registries for [Stage 1](EXPERIMENT_REGISTRY.jsonl), [Stage 2](results/s2/runs.csv), [Stage 3](results/s3/summary2/runs.csv) and [Stage 4](results/s4/report/runs.csv). Stage 4 entries include hashes, seeds, revisions, resource counts and paths to raw records. [Curves](results/s4/report/curves.csv), [common budgets](results/s4/report/matched.csv), [thresholds](results/s4/report/thresholds.csv) and [GPU telemetry](results/s4/report/meters.csv) share the trial identifiers.

## Reproduction in PowerShell 7

Run from E:\GENE in the [recorded environment](results/environment.json) with Python 3.10, PyTorch 2.6.0+cu124, NumPy 1.26.4, pandas, Matplotlib and the existing project dependencies. Keep the local corpus and tokenizer cache matching the manifest. All 56 final weight archives (.npz) are versioned. The optimizer checkpoints (.pt) stay local. CPU replay uses the portable archives and original data. The challenge also checks local checkpoint hashes.

```powershell
git rev-parse HEAD
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
python -m pytest -q test_core.py test_probes.py stage2/test_stage2.py stage3/test_stage3.py stage4/test_stage4.py --tb=short
python -m stage4.report "results/s4/check-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
```

For a fresh study use a new directory and run one GPU wrapper at a time. Check each pilot against [the stopping rule](stage4/panel.json) before continuing its panel. The Role follow-up was selected after the initial transfer probe. Run timings and energy depend on machine load.

```powershell
$tag = 'repeat-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
$out = "results/s4/$tag"
New-Item -ItemType Directory -Path $out
./stage4/run.ps1 "$tag/pilot" study pilot
./stage4/run.ps1 "$tag/language" study lm
./stage4/run.ps1 "$tag/mixed" study struct
python -m stage4.reuse "$out/reuse"
python -m stage4.evidence "$out/evidence"
python -m stage4.transfer "$out/transfer"
./stage4/run.ps1 "$tag/bench" bench
./stage4/run.ps1 "$tag/role/pilot" study -Options @('pilot','role')
./stage4/run.ps1 "$tag/role/language" study -Options @('lm','role')
./stage4/run.ps1 "$tag/role/mixed" study -Options @('struct','role')
python -m stage4.transfer "$out/role/transfer"
python -m stage4.identify "$out/identify"
python -m stage4.report "$out/report"
python -m stage4.repair "$out/repair"
python -m stage4.challenge "$out/challenge"
```
