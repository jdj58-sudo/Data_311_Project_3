"""Execute every notebook in order and save the outputs in place.

The slides embed *saved* notebook outputs, so run this (or run each
notebook yourself, top to bottom, in this order) before rendering:

    python run_notebooks.py
    quarto render presentation.qmd
"""
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

NB_DIR = Path(__file__).resolve().parent / "notebooks"
ORDER = [
    "01_data_and_split.ipynb",      # shared split (must come first)
    "02_member1_linear.ipynb",      # four members, any order
    "03_member2_linear.ipynb",
    "04_member3_knn.ipynb",
    "05_member4_knn.ipynb",
    "06_model_comparison.ipynb",    # needs all four saved models
    "07_prediction_intervals.ipynb",
    "08_final_results.ipynb",       # assessment set: run last
]

only = sys.argv[1:]  # optionally: python run_notebooks.py 03_member2_linear.ipynb
for name in ORDER:
    if only and name not in only:
        continue
    path = NB_DIR / name
    print(f"Running {name} ...", flush=True)
    nb = nbformat.read(path, as_version=4)
    NotebookClient(nb, timeout=1000, kernel_name="python3",
                   resources={"metadata": {"path": str(NB_DIR)}}).execute()
    nbformat.write(nb, path)
print("All notebooks executed.")
