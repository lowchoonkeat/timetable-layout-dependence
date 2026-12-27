# Layout dependence in automatic timetable extraction

Research code and derived results accompanying the paper

> "Where Automatic Timetable Extraction Breaks at an Unseen University: A Case Study of Layout Dependence"
> (status: manuscript in preparation)

Authors: Low Choon Keat, Yong Han Siang, Loh Kher Qin, Phoon Gar Chi, Loo Bee Wah.

## Main result

Full system, standard condition, in percent (F1 / coverage / selective risk):

- Bahria University (unseen university): 40.60 / 56.48 / 43.75. **The method failed its criteria here.**
- TAR UMT 202601 (a later session of a known university): 83.65 / 93.83 / 13.60. **It also failed here**, because the
  selective risk is above the 5% limit.
- With the page layout taken from the reference (a diagnostic, not the method's performance):
  Bahria 83.89 / 93.23 / 13.06, TAR UMT 92.71 / 98.75 / 6.70.

## Contents

| Path | What it is |
| --- | --- |
| `code/` | Method, evaluation and experiment scripts, `stairauto` package, unit tests, requirement files |
| `code/export_public_counts.py` | Made the files in `results/` from private result files (cannot be run from this repository) |
| `paper/` | Scripts for the numbers, tables and figures of the paper, with `numbers.json` and `intervals.json` |
| `results/counts_*.json` | Per timetable, variant and condition: correct, wrong and reference event counts, under neutral ids |
| `results/model_summary.json` | Numbers of the frozen model (weights, thresholds) and SHA-256 hashes of the frozen sources |
| `results/verify_counts.py` | Recomputes F1, coverage and selective risk from the count files |
| `data_sources.csv` | Public timetable files used: pages, size, SHA-256 and source address |

In the count files, `normal` is the standard condition (clean, blurred, JPEG and half-size images pooled).

## Check the reported numbers

Needs only Python 3 (standard library). From the repository root:

```
python results/verify_counts.py
```

Names in the files and in the paper: `M0` Single OCR, `M1` Vote, `M2` A, `M2b` B, `M3` A+B, `M4` full system,
`M4-noA` and `M4-noB` full system without A or B. The other variants are extra ablations.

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

Result in the authors' CPU environment: 104 tests, 87 pass, 11 are skipped and 6 end in an error.

- Skipped: 6 need the Bahria PDFs, 1 needs TAR UMT PDFs, and 4 need the freeze records, which are not included
  (their skip message says "not frozen yet").
- Errors: 5 need timetable PDFs that are not included (2 DSU, 3 COMSATS 2024), and 1 needs a CUDA GPU.

## What is not included, and why

- Timetable PDFs and images, all TAR UMT material, the text read by the recognizers, the reference strings, the
  training pairs of the model and the project log. They contain names of staff or belong to the universities.
- Recognition and vision-language models (third-party downloads).

As a consequence, **the experiments cannot be rerun end to end from this repository alone**. Scripts that need the
missing files stop with a file error; this includes `paper/data/*.py` and `paper/tables/make_tables.py`.
`paper/figures/fig1` to `fig6` run from `numbers.json` (they need matplotlib); `fig7` needs the Bahria PDFs.
The addresses in `data_sources.csv` may stop working or serve a newer file; compare the SHA-256.

## Differences from the version used for the experiments

- One line of `code/stairauto/config.py` differs (the default cache folder is now `.cache` under `code/`), so the hash
  of that file differs from the one in `results/model_summary.json`.
- In `code/tests/`, some example strings (person names, room
  and course codes) were replaced by invented ones.

No license file is provided with this repository.
