"""Rebuild every number, table and figure of the paper:  <stair-auto venv python> paper/data/build_all.py

Reads stair-auto and the public Bahria PDFs; writes only inside paper/data, paper/tables and paper/figures.
No model or OCR is run.
"""
import os
import subprocess
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8')
SCRIPTS = ['data/make_numbers.py', 'tables/make_tables.py', 'figures/fig1_pipeline.py', 'figures/fig2_templates.py',
           'figures/fig3_dev_test.py', 'figures/fig4_loss.py', 'figures/fig5_ab.py', 'figures/fig6_baselines.py',
           'figures/fig7_failures.py']

failed = []
for name in SCRIPTS:
    path = PAPER / name
    print('==', name, flush=True)
    run = subprocess.run([sys.executable, str(path)], cwd=path.parent, env=ENV, capture_output=True, text=True,
                         encoding='utf-8')
    print(run.stdout + run.stderr, end='', flush=True)
    if run.returncode or 'CHECK' in run.stdout or ('mismatches:' in run.stdout and 'mismatches: 0' not in run.stdout):
        failed.append(name)
print('FAILED: ' + ', '.join(failed) if failed else 'all built, no layout problem, no mismatch')
sys.exit(1 if failed else 0)
