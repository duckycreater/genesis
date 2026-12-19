# Project Genesis · Stage 3 · 19 December 2026

**INCONCLUSIVE. G1 remains open. No flagship selected.** Local branch `research/stage3` began at `research/stage2`, revision `d11e0e1`. Keep all prior artifacts. No scaling, paid resources, publication or release. The user's pasted requests govern execution. The Word document remains a technical reference.

## Decision

- [Decision packet](stage3/REPORT.md) covers transfer, sample efficiency, language and code, interventions, uncertainty, actual costs and rejection criteria. [Audit](stage3/AUDIT.md) covers six frozen checkpoints, state recovery, predictive partitions, active L*, neural controls and counterexamples. [Formulations and prior art](stage3/MECHANISMS.md) distinguish tested mechanisms from earlier work and untested alternatives.
- At alternating positions, successor tests recovered six unnamed intermediate classes in all six trained models. The post-hoc fit needed no prediction head, gold labels, transition table or fixed class count. The underlying weights had supervised training. A two-step boundary was selected after inspection. Untrained controls failed. The result does not establish autonomous discovery in open-ended settings.
- Passive state identification worked on reversible systems but failed on irreversible and delayed ones. Neural pseudo-observations made recovery less reliable. Hard addressing made earlier keys easier to retrieve. Relabeling keys, repeated writes, weak language context use and uncertainty loss defeat the generality claim.
- Keep B01 as the Transformer control, A as a recurrent comparator and Hard as a retrieval probe. Do not scale N. No mechanism has a demonstrated novelty or overall resource advantage. The next discriminating experiment is adaptation to fresh key alphabets with noisy observations and incompatible overwrite and accumulation requirements, compared with explicit retrieval, filtering and equal-time language baselines.

## Evidence and gates

[Requirements](REQUIREMENTS.yaml), [decision history](RESEARCH_LEDGER.md), [original contract](CONTRACT.md), [source manifest](DATA_MANIFEST.json), [Stage 1 registry](EXPERIMENT_REGISTRY.jsonl), [Stage 2 registry](results/s2/runs.csv), [Stage 3 registry](results/s3/summary2/runs.csv), [paired budgets](results/s3/summary2/matched.csv), [GPU telemetry](results/s3/summary2/meters.csv) and [compute ledger](COMPUTE_LEDGER.jsonl) remain canonical. Previous state files are available through `git show d11e0e1:CURRENT_STATE.md` and `git show 92ae6c7:CURRENT_STATE.md`.

| Section 54 gate | Status |
|---|---|
| G0 | Implemented checks pass. [55 regression tests](results/s3/regression.txt) and [artifact checks](results/s3/check/meta.json). Formal independent review outstanding. |
| G1 | **Open.** Short three-seed English and code pilots and step parity are available. The stable P0-scale pilot and independent review remain outstanding. |
| G2 | **Inconclusive.** Performance depends on task and seed. No joint composition, recall and language advantage. D2 section 82 and Genesis section 105 are unconfirmed. |
| G3–G7 | Blocked by prior gates. No release or ranking claim. |

All Stage 3 training was local, from scratch. The six older networks were loaded for diagnostics only. No frozen test scoring, no external provider spend. Original Genesis and D2 archives remain unavailable. The selector tie analysis is an independent reconstruction. [Stage 2 evidence](stage2/REPORT.md) and [historical audit](stage2/AUDIT.md) are unchanged.

## Reproduction in PowerShell 7

From E:\GENE use the existing Windows environment, Python 3.10.0, PyTorch 2.6.0+cu124, NumPy 1.26.4, scikit-learn 1.3.2, SciPy 1.15.3, pandas, Matplotlib and threadpoolctl. See the [system record](results/environment.json). Source cache and neural .pt checkpoints stay local and are excluded from Git. Exact Stage 1 checkpoint hashes are required for audit, phase, odd and check. The Stage 3 CPU GRU archives are versioned. The matched report requires the sibling raw runs and local checkpoints. No original archive execution is implied.

```powershell
git rev-parse HEAD
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
python -m pytest -q test_core.py test_probes.py stage2/test_stage2.py stage3/test_stage3.py --tb=short
$tag = 'repeat-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
$out = "results/s3/$tag"
New-Item -ItemType Directory -Path $out
python -m stage3.audit "$out/audit"
python -m stage3.phase "$out/phase"
python -m stage3.discovery "$out/discovery"
python -m stage3.odd "$out/odd"
./stage3/run.ps1 "$tag/pilot" study pilot
# Apply stage3/panel.json stop criteria before continuing.
./stage3/run.ps1 "$tag/language" study lm
./stage3/run.ps1 "$tag/mixed" study struct
python -m stage3.probes "$out/probes"
./stage3/run.ps1 "$tag/bench" bench
python -m stage3.stress "$out/stress"
python -m stage3.binary "$out/binary-pilot" pilot
python -m stage3.binary "$out/binary"
python -m stage3.extra "$out/extra"
python -m stage3.report "$out/summary2"
python -m stage3.check "$out/check"
```

Use one training process on the GPU at a time and inspect exit codes. [Registered pilot and neural comparison](stage3/panel.json) entered at `c905f8f`. The structural generator entered at `1c8f52f`, the alternating extraction at `2864824`, and the binary control at `52e2103`. Raw JSON records the revision at trial start and wrapper JSON records the revision at exit. Other work was committed while jobs ran. Discovery and follow-up ablations are exploratory. Timings and hashes of new runs will differ. Keep the truncated language meter record, [initial reporting failure](results/s3/summary/failure.txt) and the corrected summary separately.
