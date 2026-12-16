"""Paths used by all scripts. Edit these three lines before running."""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))

# Folder containing the ADNI CSV files you downloaded from adni.loni.usc.edu
DATA_DIR = os.path.join(ROOT, "data")

# Module out-of-fold scores (written by scripts 01-04, read by later scripts)
SCORES_DIR = os.path.join(ROOT, "outputs", "scores")

# Figures, tables and nested-CV results
RESULTS_DIR = os.path.join(ROOT, "outputs", "results")

for _d in (SCORES_DIR, RESULTS_DIR):
    os.makedirs(_d, exist_ok=True)
