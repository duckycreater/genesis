# Project Genesis | Stage 6 | 19 December 2026

**INCONCLUSIVE. G1 OPEN. No architecture promoted.** Branch `research/stage6` started from `research/stage5` at `df77c89`. The Stage 6 pasted request controls scope and V4.0 section 54 defines the acceptance system. All fits were local. No external weights, paid services, publication, scale-up or frozen evaluations. Cloud spend remains USD 0. Historical Genesis and D2 archives remain unavailable.

## Decision and next actions

[Stage 6 packet](stage6/REPORT.md) · [Frozen protocol](stage6/PLAN.md) · [Identifiability and limitations](stage6/LIMITS.md) · [Prior-art decisions](stage6/REVIEW.md) · [Additional controls](stage6/CHALLENGE.md) · [Decision history](RESEARCH_LEDGER.md)

1. Suspend the aligned span as an architectural candidate. Keep the raw quadratic fit, supplied invariant features, paired transformation estimates, context and frequency baselines for diagnostics. No general gain over established methods. Gating reduced target labels but increased lifetime time and total labeled observations on the mixed stream. Unannounced changes broke retention and reuse.
2. The next decision-changing test would require an independently specified task stream with costly or missing landmark correspondence and new functions outside the fitted polynomial envelope. Match acquisition, calibration and query costs against a source-free solver. Require retention and a semantic task with demonstrably nonconstant baseline responses. This is a proposal. The present study has stopped.
3. Continue to preserve every existing result and failure. Keep one GPU process at a time and separate rerun directories. Do not scale or release.

| Section 54 | Status |
|---|---|
| G0 | Implemented checks PASS. [116 tests](results/s6/tests.txt) and [36 replayed domain scores](results/s6/report/replay.csv). Formal independent review outstanding. |
| G1 | OPEN. Promotion BLOCKED. No stable qualifying P0 candidate, complete candidate tiny-overfit evidence or reviewer sign-off. |
| G2 | INCONCLUSIVE. No joint transfer, economy, retention and semantic benefit. Sections 82 and 105 remain unconfirmed. |
| G3–G7 | BLOCKED by prior gates. |

## Evidence

[Requirements](REQUIREMENTS.yaml) · [Original contract](CONTRACT.md) · [Original data](DATA_MANIFEST.json) · [Development additions](stage5/sources.json) · [Compute ledger](COMPUTE_LEDGER.jsonl)

Experiment records remain [Stage 1](EXPERIMENT_REGISTRY.jsonl), [Stage 2](results/s2/runs.csv), [Stage 3](results/s3/summary2/runs.csv), [Stage 4](results/s4/report/runs.csv) and [Stage 5](results/s5/report/runs.csv). Stage 6 has a [source manifest](results/s6/source/meta.json), [transfer measurements](results/s6/transfer2/raw.csv), [lifetime comparisons](results/s6/report/lifetime.csv), [neural registry](results/s6/report/runs.csv) and [meters](results/s6/report/meters.csv). Further per-seed results are linked in the decision packet. The initial [broadcasting failure](results/s6/transfer/failed.txt) is retained. Earlier reproduction instructions are preserved via `git show df77c89:CURRENT_STATE.md` and the preceding commits it references.

## Reproduction in PowerShell 7

Use E:\GENE with the [recorded environment](results/environment.json), Python 3.10, PyTorch 2.6.0+cu124, NumPy 1.26.4, scikit-learn 1.3.2, SciPy, pandas, threadpoolctl, tokenizers and Matplotlib. Keep the pinned BPE and matching local train/development cache. Downloaded sources are never executed. Check the development manifest with the existing corpus helper. Hash drift stops the replay. The six source archives and six neural weight archives are versioned. Optimizer states stay local.

```powershell
git rev-parse HEAD
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest -q test_core.py test_probes.py stage2/test_stage2.py stage3/test_stage3.py stage4/test_stage4.py stage5/test_stage5.py stage6/test_stage6.py --tb=short
python -m stage5.corpus
python -m stage6.report "results/s6/check-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
```

For a new complete experiment, use the following order. Check each exit status before continuing. The two GPU wrappers run sequentially. CPU analyses read data only from their sibling run directories, except the historical audit of Stage 5. The audit also records the current canonical document hashes, which change as the project progresses. It requires the original V4.0 reference document at E:\AI_Flagship_Genesis_v4.0.docx. Timings and energy vary by machine load.

```powershell
$tag='repeat-'+(Get-Date -Format 'yyyyMMdd-HHmmss')
$out="results/s6/$tag"
New-Item -ItemType Directory -Path $out
python -m stage6.audit "$out/audit"
python -m stage6.acquire "$out/source"
python -m stage6.transfer "$out/transfer2"
python -m stage6.identity "$out/identity"
python -m stage6.stream "$out/stream"
./stage6/run.ps1 "$tag/language" lm
./stage6/run.ps1 "$tag/semantic" semantic
python -m stage6.challenge "$out/challenge"
python -m stage6.literals "$out/literals"
python -m stage6.report "$out/report"
```
