# DATA 322 presentation template

Slides are written in `presentation.qmd` and rendered with Quarto to a
revealjs (HTML) deck. The slides contain **no code**: every table, plot and
number is the saved output of a labelled cell in a notebook, pulled in with
`{{< embed notebook.ipynb#label >}}`.

## Folder layout

```
presentation.qmd            the 14-slide deck
run_notebooks.py            runs all notebooks in order
data/sample_data.csv        20 rows: y, x1, x2 (numeric), x3 (A/B/C)
data/split.csv              the shared train/selection/assessment split
notebooks/shared.py         paths, variable roles, MAE, load_split(), table helpers
notebooks/pi_methods.py     t-based, quantile, conformal, CQR prediction intervals
notebooks/01_data_and_split.ipynb     descriptives + creates the split  -> Dataset, Split slides
notebooks/02_member1_linear.ipynb     Member 1 (linear regression)     -> Member 1 slide
notebooks/03_member2_linear.ipynb     Member 2 (linear regression)     -> Member 2 slide
notebooks/04_member3_knn.ipynb        Member 3 (kNN)                   -> Member 3 slide
notebooks/05_member4_knn.ipynb        Member 4 (kNN)                   -> Member 4 slide
notebooks/06_model_comparison.ipynb   loads the 4 saved models, selection MAE -> Comparison, Best model
notebooks/07_prediction_intervals.ipynb   compares 4 PI methods on selection -> PI slide
notebooks/08_final_results.ipynb      assessment MAE + example intervals -> Key results
models/                     saved final models (*.joblib) and choices (*.json)
tutorial/                   short Quarto + revealjs syntax tutorial
```

## Workflow

1. `01_data_and_split.ipynb` creates `data/split.csv` once. Never re-create it.
2. Each member works only in their own notebook, using the **training** set
   (tuning by leave-one-out CV), and saves a final model to `models/memberN.joblib`.
3. `06` compares the four models on the **selection** set; `07` picks an interval
   method on the selection set; `08` touches the **assessment** set once.
4. Refresh outputs and render:

```
python run_notebooks.py
quarto render presentation.qmd
```

Team names live in two places: `author:` in `presentation.qmd` and `MEMBERS`
in `notebooks/shared.py`. Set `repo-url:` in the qmd header to your GitHub repo.

Requires: pandas, scikit-learn, matplotlib, scipy, joblib, tabulate, nbclient.

PowerPoint output is not recommended: Quarto drops tables and figures embedded
from notebooks when rendering to pptx.
