<div align="center">

# SciCode-Verified

**A human-verified benchmark for scientific code generation**

[Paper](https://arxiv.org/abs/2608.04975) ·
[Dataset](https://huggingface.co/datasets/shhu2001/SciCode-Verified) ·
[Historical v2 data](https://github.com/flyingwagner/scicode-verified/releases/tag/data) ·
[Run the benchmark](#run-it) ·
[Evaluation protocol](#evaluation-protocol) ·
[Audit trail](CLEANING_LOG.md) ·
[Upstream SciCode](https://github.com/scicode-bench/SciCode)

[![arXiv](https://img.shields.io/badge/arXiv-2608.04975-b31b1b.svg)](https://arxiv.org/abs/2608.04975)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-Dataset-FFD21E)](https://huggingface.co/datasets/shhu2001/SciCode-Verified)
[![Dataset](https://img.shields.io/badge/dataset-v2.4-4c6ef5)](scicode_verified/manifest.json)
[![Problems](https://img.shields.io/badge/problems-64-7950f2)](scicode_verified/problems_test.jsonl)
[![Scored subproblems](https://img.shields.io/badge/scored_subproblems-287-9c36b5)](scicode_verified/manifest.json)
[![License](https://img.shields.io/badge/license-Apache--2.0-2f9e44)](eval_clean/vendor/LICENSE)

</div>

## News

- **December 2026 — v2.4:** Added explicit input/output beam-translation expansion conventions
  and corrected the background rotation/axial-shift index order in **22.3**; specified the
  per-particle first-order-in-`dt` collision-probability convention in **80.7**
  ([`ledger/R11.jsonl`](ledger/R11.jsonl)). Frozen HDF5 targets are unchanged from `v2.2`/`v2.3`
  (`md5: 32c5602f2bf08393f917f03ff0b80d40`). See the
  [v2.4 notes](scicode_verified/README.md#v24-convention-and-background-formula-fixes).
- **December 2026 — v2.3:** Clarified boundary-condition ordering in **13.9** (and **13.10**),
  checkpoint indexing in **13.13**/**13.15**, ODE tolerance in **52.2**, and reduced-unit
  parameters in **64.6**; increased Monte Carlo sample size in **14.2** (`Navg=12000`) and
  tightened verifier checks in **50.1**, **64.6**, and **79.1** ([`ledger/R10.jsonl`](ledger/R10.jsonl)).
  Frozen HDF5 targets are unchanged from `v2.2` (`md5: 32c5602f2bf08393f917f03ff0b80d40`).
  See the [v2.3 notes](scicode_verified/README.md#v23-specification-and-verifier-refinements).
- **November 2026 — v2.2:** Step **55.4** now checks the returned field and spectrum
  against the prescribed 10000-step reference, with `atol=rtol=5e-9`, retaining the
  stripe checks. Only these two target arrays per case were replaced. All 27 checked
  with-background runs are unchanged; five scored no-background runs lose one
  subproblem each, with no main-problem changes. See the
  [version notes and limitations](scicode_verified/README.md#v22-field-and-spectrum-checks).
- **November 2026 — v2.1:** Step **62.5** now checks that `H`, `conn_Sz`, and
  `conn_Sp` share one consistent unitary change of basis, in addition to the existing
  checks. Prompts, gold targets, and all other tests are unchanged. See the
  [change record](ledger/R8.jsonl) and [version notes](scicode_verified/README.md#v21-test-only-update).
- **August 2026:** The [SciCode-Verified paper](https://arxiv.org/abs/2608.04975) is now on arXiv,
  and the versioned `v2` benchmark data is available on
  [Hugging Face](https://huggingface.co/datasets/shhu2001/SciCode-Verified).

SciCode-Verified is an independent, human-in-the-loop correction of the
[SciCode](https://github.com/scicode-bench/SciCode) test benchmark. It preserves the scientific
reasoning challenge while repairing contradictions, missing conventions, incorrect frozen
targets, non-deterministic tests, and other defects that can reject valid solutions.

<table>
  <tr>
    <td align="center"><strong>262</strong><br>verified corrections</td>
    <td align="center"><strong>63 / 64</strong><br>problems changed</td>
    <td align="center"><strong>192 / 262</strong><br>defects that reject correct code</td>
    <td align="center"><strong>155 / 287</strong><br>affected subproblems</td>
  </tr>
</table>

## How one defect becomes a benchmark-wide failure

<img src="assets/paper-defect-mechanism.png" width="100%" alt="A benchmark defect propagating through cumulative subproblems and causing a false whole-problem failure">

SciCode subproblems are cumulative, and a whole problem passes only when every scored
subproblem passes. One defective specification, frozen answer, or test can therefore propagate
downstream and erase an otherwise correct solution. The audit found this score-suppressing
failure mode in **58 of 64 main problems**.

## Matched re-evaluation

The figure below reports the manuscript's **v2** evaluation. Later verifier revisions
are documented separately; use matching dataset versions and regrading summaries.

<img src="assets/paper-before-after.png" width="100%" alt="Paper figure comparing original SciCode and SciCode-Verified accuracy for twelve frontier model snapshots">

In the manuscript's matched twelve-model-snapshot evaluation, changing only the benchmark data moves the
observed frontier from **45.3–60.3% to 83.7–98.3%** on subproblems, and from
**9.4–26.6% to 68.8–92.2%** on whole problems. The model output protocol, evaluation harness,
with-background condition, pass@1 setting, and multi-environment-OR grading are held fixed.

> SciCode-Verified is not an easier rewrite. Corrections state what is required to make each
> task well posed and its grading faithful. Weak tests are tightened; the scientific
> derivations and algorithms remain the model's responsibility.

## Reproducible by construction

Every accepted correction is recorded in a ledger, propagated from a single source of truth,
and checked against the released JSONL, HDF5, and manifest. See
[`CLEANING_LOG.md`](CLEANING_LOG.md) for the complete audit and
[`analysis/README.md`](analysis/README.md) for release statistics.

## Run it

Clone the repository and install the small runtime:

```bash
git clone https://github.com/flyingwagner/scicode-verified.git
cd scicode-verified
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip openai h5py numpy scipy matplotlib sympy huggingface_hub
```

Download the released grading targets from Hugging Face and verify their checksum:

```bash
hf download shhu2001/SciCode-Verified test_data_cleaned.h5 \
  --repo-type dataset \
  --revision v2.4 \
  --local-dir scicode_verified
md5sum scicode_verified/test_data_cleaned.h5
# 32c5602f2bf08393f917f03ff0b80d40
```

The GitHub [`data` release](https://github.com/flyingwagner/scicode-verified/releases/tag/data)
retains the historical **v2** targets. They are not interchangeable with the v2.2–v2.4 HDF5;
download the matching version above for the current checkout.

Run a one-problem smoke test:

```bash
export DEEPSEEK_API_KEY="..."
python eval_clean/run_deepseek_eval.py \
  --model pro \
  --dataset cleaned \
  --background on \
  --run smoke \
  --only 58 \
  --workers 1
```

Runs are resumable. Generated code, raw responses, per-step scores, and aggregate results are
saved under `eval_clean/ds_runs/`. OpenRouter models work with the same entry point by setting
`OPENROUTER_API_KEY` and passing the raw model slug to `--model`.

For generation-only runs, cached re-grading, provider configuration, and original-versus-
verified comparisons, see [`eval_clean/README.md`](eval_clean/README.md).

## Evaluation protocol

| | Canonical setting |
|---|---|
| Evaluation set | 64 main problems / 287 scored subproblems |
| Sampling | pass@1 |
| Whole-problem score | Pass only if every scored subproblem passes |
| Context | With and without background reported separately |
| Step construction | Cumulative: step *k* receives code from steps `1..k-1` |
| Timeout | 1,800 seconds per step and environment |
| Environment drift | Pass if correct in either pinned 2024-era or 2025-era scientific Python |
| Integrity | Dataset hashes must match `scicode_verified/manifest.json` |

The release excludes original test problem 2 because its specification does not determine a
unique, verifiable answer. The remaining 64 problems are the exact matched set used in the
before/after evaluation above.

## Repository map

| Path | What it contains |
|---|---|
| [`scicode_verified/`](scicode_verified/) | Released benchmark, source problems, target patches, and manifest |
| [`eval_clean/`](eval_clean/) | Portable generation, scoring, and re-grading harness |
| [`analysis/`](analysis/) | Machine-readable defect and evaluation analyses |
| [`ledger/`](ledger/) | Per-change provenance and focused defect investigations |
| [`tools/`](tools/) | Dataset assembly and release verification gate |

The current `test_data_cleaned.h5` is distributed through the
[Hugging Face dataset](https://huggingface.co/datasets/shhu2001/SciCode-Verified), not Git.
[GitHub Releases](https://github.com/flyingwagner/scicode-verified/releases/tag/data)
retain the historical v2 artifact.
The evaluator verifies its hash before running.

## Attribution

SciCode-Verified is derived from SciCode and redistributed under the Apache License 2.0. The
vendored upstream notice and license are in [`eval_clean/vendor/`](eval_clean/vendor/). If you
use this release, please cite both the original SciCode benchmark and SciCode-Verified.

```bibtex
@article{hu2026scicodeverified,
  title         = {{SciCode-Verified}: How Benchmark Defects Underestimated the Scientific-Coding Ability of Language Models},
  author        = {Hu, Sihan and Huang, Lyuhan and Deng, Youjin and Chen, Kun},
  year          = {2026},
  eprint        = {2608.04975},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SE},
  url           = {https://arxiv.org/abs/2608.04975}
}
```
