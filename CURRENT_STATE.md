# Genesis · first research milestone · 19 December 2026

**Decision — INCONCLUSIVE for a general architecture.** Keep the two-reflection recurrence as a state-tracking control. Use A as the recurrent language control. Do not scale or integrate mechanisms yet.

Branch `research/stage1` in E:\GENE. Latest experimental code revision `e664405`, trainer revision `5e96c4a`. The workspace started empty with no Git history. All commits are local. See the [research packet](RESEARCH_LEDGER.md), [curves](results/curves.png), [raw run registry](EXPERIMENT_REGISTRY.jsonl), [operator contract](CONTRACT.md), [requirements](REQUIREMENTS.yaml) and [table audit](results/audit.csv).

## Gate review

| Section 54 | Evidence and decision |
|---|---|
| G0 | **PASS for the tested WP01 checks**. [23 tests](results/tests-final.txt) including algebra, finite differences, scan parity, future perturbation, padding, reset, batch isolation, cache decoding, optimizer restore and tiny overfit. Data and licenses recorded. Formal gate review remains **INCONCLUSIVE** pending independent reviewer. No separate reviewer has signed off. |
| G1 | **INCONCLUSIVE**. Development smoke curves exist for B01 and B02 A/S/R/N. No stable multi-seed natural pilot at P0 scale. |
| G2 | **INCONCLUSIVE**. No confirmed joint LM, composition and recall advantage. D2 section 82 and Genesis section 105 have no neural results. |
| G3–G7 | **BLOCKED** by prior gates. No scale, main training, serving, publication, external submission or rank. |

These are exploratory runs. No promotion or threshold change. The earlier FP32 gradient failures for R and N are preserved in results/test1.txt. Mixed FP64 accumulation fixed them at the original tolerances. The first symbolic gradient fixture assumed all outputs reachable. The corrected fixture represents absent outputs by zero and differentiates a positive-probability event. Initial state training stopped at step zero on 32-bit Windows labels. Explicit int64 fixed it. See the [compute ledger](COMPUTE_LEDGER.jsonl).

## Evidence and environment

- All 110 numbered sections including tables and references were inspected via Word XML. Section 110 is reference material. The pasted request controls this work. Original source hash in REQUIREMENTS.yaml. No PDF, original Genesis or D2 archive, or matching extracted experiment suite found in the workspace, local searches of E: and the user profile, or connected Drive and Dropbox searches. **BLOCKED** for executing the originals and checking packaged raw files. Do not conflate independent reconstructions with original code reruns. If archives appear, inspect and hash before running, then compare against results/stream in a new directory.
- [Machine report](results/environment.json) and Windows CIM show i7-13650HX, 14 cores, 23.80 GiB RAM, 95.36 GiB free at capture, RTX 4060 Laptop GPU with 8,188 MiB, driver 572.83. CUDA build 12.4, FP64/FP32/FP16/BF16 GEMM and backward finite. No BF16 model claim. Training used installed Python 3.10.0, PyTorch 2.6.0+cu124, NumPy 1.26.4. Isolated probes used Python 3.12.13 and NumPy 2.3.5. The document lists Python 3.12.16. No OS or driver changes.
- Local training completed 44 runs and recorded one aborted attempt. 11,520,000 inputs and 7,027,200 targets include repeat exposures across all runs. Approximately 9.69 trillion training product FLOPs. GPU sampling spans 374.87 seconds and about 10.02 kJ including display activity. [GPU telemetry](GPU_LEDGER.jsonl) and [step and decode metrics](results/metrics.csv) separate timing boundaries. **USD 0 cloud** this session. Missing system electricity, setup, manual analysis and unmetered test costs preclude a complete financial total.
- [Data manifest](DATA_MANIFEST.json) freezes train, dev and test. English sources are [Pride and Prejudice](https://www.gutenberg.org/ebooks/1342), [Frankenstein](https://www.gutenberg.org/ebooks/84) and [Alice](https://www.gutenberg.org/ebooks/11), with headers and footers removed per [source terms](https://www.gutenberg.org/policy/license.html). Code is one Python file per repository, with BSD notices retained in cache and linked by hash in the manifest. Text and code passed a normalized 16-word exact overlap check. This cannot rule out all paraphrases or shared short idioms. Data was treated as text. No code from the corpus was executed. No redistribution planned.
- Shared byte BPE was fit on the two training sources only. Final evaluation documents were tokenized and hashed at freeze, never scored. S3 sequences of length 64 are reserved for a future locked evaluation. Do not use the public D2 and Genesis examples or the new stress cases for confirmation. New structural holdouts and seeds are required for future claims.
- Dependency versions are in the environment report. Installed notices include PyTorch BSD-3-Clause, NumPy BSD with bundled notices, pytest MIT, psutil BSD and Matplotlib's project license. [Tokenizers v0.22.2](https://github.com/huggingface/tokenizers/blob/v0.22.2/LICENSE) uses Apache 2.0. Local checkpoints total 87,864,184 bytes under results, excluded from Git. SHA-256 values are in the registry. The source cache and probe virtual environment also stay local.

## Reproduction in PowerShell

Use the recorded Python environments. Commands below create new run directories. Do not reuse an existing output folder. The table audit reads the existing stream reconstruction. The plotting script verifies the original local checkpoint hashes before regenerating the report.

```powershell
git rev-parse HEAD
python environment.py
python data.py
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python -m pytest -q -s test_core.py test_probes.py
# Only on a fresh machine without .probe
# uv venv .probe --python 3.12
# uv pip install --python .probe/Scripts/python.exe numpy==2.3.5
.probe/Scripts/python probes.py results/replay-symbolic
python audit.py E:/AI_Flagship_Genesis_v4.0.docx
.probe/Scripts/python bit_probe.py results/replay-packed
.probe/Scripts/python packed_control.py results/replay-control
./measure.ps1 -Folder results/replay-lm -Tasks lm
./measure.ps1 -Folder results/replay-state -Tasks state
./measure.ps1 -Folder results/replay-short -Tasks short
./measure.ps1 -Folder results/replay-controls -Tasks terminal,extended
python stress.py results/replay-stress
python report.py
```

The serial audit reads results/short checkpoints. Raw JSON holds each resolved task configuration, training steps, seeds, data hashes and revision. Earlier protocol hashes reflect the protocol at the time of each run. The last protocol adds follow-ups. The raw Python generator uses Windows NumPy defaults, so bytewise reproduction assumes this platform. In a fresh checkout restore local artifacts or recreate the expected directories with measure.ps1. Frozen source drift stops preparation. Never silently replace a manifest.

## Next decision

**WP01 H1.** Find why the reflection seed with good extrapolation differs from the other two. On development inputs only, test whether products learned for the six operations respect the group law when applied to reachable hidden states. Compare residual error against composition length and early-token sensitivity. Include an identity-insertion control, a matched-size signed model and a close reflection-product baseline. Reject the length-robustness hypothesis if sensitivity still collapses outside training. Record a separate fresh split before confirmation. Before G1, broaden the English and code sources and establish a stable repeated LM pilot. No C01 routing, C02 windows, D2 neural reads or Genesis S1 integration has been validated. The logged symbolic controls do not substitute for these tests.
