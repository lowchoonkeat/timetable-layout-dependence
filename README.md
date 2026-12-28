# Layout dependence in automatic timetable extraction

Research code and derived results accompanying the paper

> "Where Automatic Timetable Extraction Breaks at Unseen Universities: A Case Study of Layout Dependence"
> (status: manuscript in preparation)

Authors: Low Choon Keat, Yong Han Siang, Loh Kher Qin, Phoon Gar Chi, Loo Bee Wah.

## Main result

Full system, standard condition, in percent (F1 / coverage / selective risk):

- Bahria University (unseen university): 40.60 / 56.48 / 43.75. **The method failed its criteria here.**
- TAR UMT 202601 (a later session of a known university): 83.65 / 93.83 / 13.60. **It also failed here**, because the
  selective risk is above the 5% limit.
- With the page layout taken from the reference (a diagnostic, not the method's performance):
  Bahria 83.89 / 93.23 / 13.06, TAR UMT 92.71 / 98.75 / 6.70.

## RQ5 follow-up: Hybrid

Hybrid takes the field roles (which text position is the course and which is the venue) from the strings that
Qwen3.5-9B returns for the page. It keeps the geometry of the frozen method for times. F1 in percent on clean
pages:

| Set | Status | Hybrid | Full system | Single OCR | Hybrid minus full system, points [95% interval] |
| --- | --- | --- | --- | --- | --- |
| AUCSE | prespecified | 16.71 | 85.79 | 96.32 | −69.08 [−89.74, −53.65] |
| Bahria | exploratory | 65.46 | 39.01 | 38.82 | +26.45 [+18.98, +34.21] |
| TAR UMT 202601 | exploratory | 56.73 | 98.44 | 97.29 | −41.71 [−58.14, −29.12] |

- **The prespecified test failed.** AUCSE is the summer school timetable of Adamas University, obtained through
  aucse.in.
- Post hoc, component A lowered F1 at AUCSE: full system minus Single OCR is −10.53 [−29.17, 0.00]. A turned 20
  events from right to wrong and none from wrong to right.
- The Bahria and TAR UMT results are exploratory, because these data had been seen before. The values of the full
  system here are for clean pages, so they differ from those under "Main result".
- The AUCSE reference is extracted automatically from the text layer of the PDF. It was checked only by AI, not by a
  person.
- The Bahria interval in the table resamples pages. The paper (v4) resamples the 13 source files instead and reports
  +26.45 [7.98, 45.59].

## RQ5 follow-up: selector S

**The test failed.** At three new universities (Excelsior Community College, Trinity College Dublin engineering and
Laikipia University), S reached F1 0, 1.27 and 0. It accepted 3 events, all correct, out of 2803 reference events.

S chooses, for a batch of pages and without labels, between the field roles of the full system and those of Hybrid,
using how consistent the strings read from the pages are. It comes with a changed teacher-name removal and an input
adapter for transposed grids and start-only time headers, which the full system and Hybrid also received. The method,
configuration and hypotheses were frozen before the test. F1 in percent on clean pages:

| Variant | Excelsior | TCD | Laikipia | Mean |
| --- | --- | --- | --- | --- |
| Full system (M4) | 0.00 | 0.00 | 0.00 | 0.00 |
| Hybrid (H) | 0.00 | 1.27 | 0.00 | 0.42 |
| S | 0.00 | 1.27 | 0.00 | 0.42 |
| Qwen3.5-9B, whole page | 4.19 | 29.35 | 15.01 | 16.18 |

Difference of the mean F1, points [95% interval]: S minus M4 +0.42 [0.00, 1.43]; S minus H 0.00 [0.00, 0.00];
S minus whole-page model −15.76 [−20.48, −11.84].

- The no-worse criterion (S not worse than M4 or H by 5 points or more) was formally met, but it is empty: the methods
  it compares with also returned almost nothing.
- The superiority hypothesis (S better than M4) was not supported.
- The gain seen in development did not carry over. On data seen before, the mean F1 over five schools was 90.87 for S
  and 83.90 for the full system (65.40 for Hybrid).
- There was one amendment after the freeze and before any prediction: two large-format TCD pages exceed the image size
  limit of one recognizer (Windows OCR) and are shrunk for it only (`code/exp_s_final_big.py`). No pipeline variant
  returned an event on these two pages.
- The references are extracted automatically from the text layer and ruling of the PDFs. They were checked only by AI,
  not by a person.

## Contents

| Path | What it is |
| --- | --- |
| `code/` | Method, evaluation and experiment scripts, `stairauto` package, unit tests, requirement files |
| `code/export_public_counts.py` | Made the files in `results/` from private result files (cannot be run from this repository) |
| `paper/` | Scripts for the numbers, tables and figures of the paper, with `numbers.json` and `intervals.json` |
| `results/counts_bahria2026.json`, `counts_tarumt202601.json` | Per timetable, variant and condition: correct, wrong and reference event counts, under neutral ids |
| `results/model_summary.json` | Numbers of the frozen model (weights, thresholds) and SHA-256 hashes of the frozen sources |
| `results/verify_counts.py` | Recomputes F1, coverage and selective risk from the count files |
| `code/exp_h.py`, `exp_h_final.py`, `stairauto/roles_vlm.py` | Hybrid: development, freeze and test runs, role choice |
| `code/stairauto/ref_aucse.py`, `ref_chula.py`, `ref_newgrid.py` | Reference readers for the schools considered in the follow-up |
| `code/export_round9_counts.py` | Made `counts_round9_*.json` and `hybrid_freeze.json` (cannot be run from this repository) |
| `paper/data/make_round9.py`, `round9.json` | Numbers of the follow-up, including the post hoc analysis |
| `results/counts_round9_*.json` | Counts of the follow-up per variant and, except TAR UMT, per bootstrap unit |
| `results/hybrid_freeze.json` | What was frozen before the test: configuration, code hashes, model files, test PDF hash |
| `results/verify_round9.py` | Recomputes the follow-up numbers from the count files |
| `code/exp_s.py`, `exp_s_final.py`, `exp_s_final_big.py` | Selector S: development, freeze and test run, amendment |
| `code/stairauto/select_s.py`, `teacher_fix.py`, `wide_input.py`, `wide_synth.py` | Choice of roles, changed teacher-name removal, input adapter and its synthetic pages |
| `code/stairauto/ref_r10_excelsior.py`, `ref_r10_tcd.py`, `ref_r10_laikipia.py`, `ref_r10_common.py`, `ref_r10_celcat.py` | Reference readers of the three test universities and their shared code |
| `code/stairauto/ref_r10_tut.py` | Reference reader for a school that was considered and not used in the test |
| `code/export_round10_counts.py` | Made `counts_round10_*.json` and `selector_freeze.json` (cannot be run from this repository) |
| `paper/data/make_round10.py`, `round10.json` | Numbers of the selector round and of the v4 corrections, including post hoc analyses |
| `results/counts_round10_excelsior.json`, `_tcd.json`, `_laikipia.json` | Test counts per variant and per bootstrap unit |
| `results/counts_round10_dev.json` | Development counts (TAR UMT pooled per session only) |
| `results/selector_freeze.json` | What was frozen before the test: configuration, hypotheses, bootstrap, code, model and PDF hashes |
| `results/verify_round10.py` | Recomputes the selector numbers from the count files |
| `data_sources.csv` | Public timetable files used: pages, size, SHA-256 and source address |

In the count files, `normal` is the standard condition (clean, blurred, JPEG and half-size images pooled).

## Check the reported numbers

Needs only Python 3 (standard library). From the repository root:

```
python results/verify_counts.py
python results/verify_round9.py
python results/verify_round9.py --intervals
python results/verify_round10.py
python results/verify_round10.py --intervals
```

The commands with `--intervals` need numpy. `verify_round9.py --intervals` also recomputes the paired bootstrap
intervals of AUCSE and Bahria; `verify_round10.py --intervals` recomputes the prespecified bootstrap of the selector
test, with and without Excelsior.

Names in the files and in the paper: `M0` Single OCR, `M1` Vote, `M2` A, `M2b` B, `M3` A+B, `M4` full system,
`M4-noA` and `M4-noB` full system without A or B. The other variants are extra ablations.

In the follow-up files, `H` is Hybrid and `qwen` is the events as Qwen3.5-9B returns them. `M4_cleanbatch` is the full
system with only the clean pages as its batch (AUCSE only). `H-agree-1.0` accepts a Hybrid event only where the model
output has an event with the same weekday, course and venue at similarity 1.0. It is descriptive only: no agreement
level was selected in development, so the second prespecified claim was not tested.

In the selector files, `S` is the selector, `S_without_repair` is S with the old teacher-name removal, `M4_repair` is
the full system with the new one, `M0_no_adapter` and `M4_no_adapter` run without the input adapter,
`qwen_no_empty_room` drops model events without a room, and `best_of_M4_H` takes per unit the better of M4 and H using
the reference (a hindsight upper bound, not a method).

## Install and run the tests

The work was done with Python 3.11 on Windows 11. The text recognition uses Windows OCR (en-GB), and some tests use
Windows fonts. `code/requirements-lock.txt` records the CPU recognition environment (it also pulls CUDA builds of
PyTorch); `requirements-gpu*.txt` record the GPU environment. Installation on a clean machine has not been tested.

```
cd code
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests
```

Result in the authors' CPU environment, with an empty cache folder: 141 tests, 123 pass, 12 are skipped and 6 end in an
error.

- Skipped: 6 need the Bahria PDFs, 1 needs TAR UMT PDFs, 1 needs cached development observations, and 4 need the freeze
  records, which are not included (their skip message says "not frozen yet").
- Errors: 5 need timetable PDFs that are not included (2 DSU, 3 COMSATS 2024), and 1 needs a CUDA GPU.

## What is not included, and why

- Timetable PDFs and images, all TAR UMT material, the text read by the recognizers, the reference strings, the
  training pairs of the model and the project log. They contain names of staff or belong to the universities.
- Recognition and vision-language models (third-party downloads).
- For the follow-up: the AUCSE PDF (see `data_sources.csv`), the predictions of the model and of all variants, and any
  TAR UMT numbers below the pooled totals.
- For the selector: the PDFs of the three test universities (see `data_sources.csv`), the reference files, the
  predictions, the readings of the pages and the raw result files.

As a consequence, **the experiments cannot be rerun end to end from this repository alone**. Scripts that need the
missing files stop with a file error; this includes `paper/data/*.py` (also `make_round9.py`), `code/exp_h.py`,
`code/exp_h_final.py`, `code/exp_s.py`, `code/exp_s_final.py`, `code/exp_s_final_big.py`, `paper/data/make_round10.py`
and `paper/tables/make_tables.py`.
`paper/figures/fig1` to `fig6` run from `numbers.json` (they need matplotlib); `fig7` needs the Bahria PDFs.
The addresses in `data_sources.csv` may stop working or serve a newer file; compare the SHA-256.

## Differences from the version used for the experiments

- One line of `code/stairauto/config.py` differs (the default cache folder is now `.cache` under `code/`), so the hash
  of that file differs from the one in `results/model_summary.json` and in `results/selector_freeze.json`.
- In `code/exp_h.py`, the path of an old cache folder is now read from `STAIR_AUTO_OLD_CACHE` (default: the current
  cache folder), so the hash of that file differs from the one in `results/hybrid_freeze.json` and in
  `results/selector_freeze.json`.
- Git stores all files with LF line endings, but some originals had CRLF. The recorded SHA-256 values are those of the
  originals, so for these files a hash matches only after LF is changed to CRLF. The text is the same.
- In the docstrings of `paper/data/make_round9.py` and `make_round10.py`, a local path was replaced by a placeholder.
- In `code/tests/`, some example strings (person names, room
  and course codes) were replaced by invented ones.

No license file is provided with this repository.
