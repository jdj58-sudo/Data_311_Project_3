"""Shared settings and helpers used by every notebook.

Everyone on the team imports from here so that the data, the variable
roles, the train/selection/assessment split and the performance metric
are defined in exactly one place.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import Markdown
from sklearn.base import clone
from sklearn.model_selection import KFold, cross_val_predict

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "biomass_model_dataset.csv"
SPLIT_FILE = ROOT / "data" / "split.csv"
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)

# ------------------------------------------------------ variable roles
RESPONSE = "TT_DW_CRM"
NUMERIC = ["DO_BH", "HT_TOT"]
CATEGORICAL = ["SPCD"]
PREDICTORS = NUMERIC + CATEGORICAL

# ------------------------------------------------------------- team
# Keep these names in sync with the `author:` list in presentation.qmd.
MEMBERS = {
    "member1": {"name": "Team Member 1", "notebook": "02_member1_linear.ipynb"},
    "member2": {"name": "Team Member 2", "notebook": "03_member2_linear.ipynb"},
    "member3": {"name": "Team Member 3", "notebook": "04_member3_knn.ipynb"},
    "member4": {"name": "Team Member 4", "notebook": "05_member4_knn.ipynb"},
}

# ------------------------------------------------------------ metric
METRIC_NAME = "wMAPE"


def wmape(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return 100 * np.abs(y_true - y_pred).sum() / np.abs(y_true).sum()


# -------------------------------------------------------------- data
def load_data():
    return pd.read_csv(DATA_FILE)


def load_split():
    """Return {"train": df, "selection": df, "assessment": df}.

    The split is created once in 01_data_and_split.ipynb and saved to
    data/split.csv. Never re-create it after models have been fit.
    """
    df = load_data()
    split = pd.read_csv(SPLIT_FILE).set_index("row")["set"]
    df["set"] = split.reindex(df.index).to_numpy()
    return {s: df[df["set"] == s].drop(columns="set")
            for s in ["train", "selection", "assessment"]}


# ------------------------------------------------- model-fitting helpers
CV_LABEL = "5-fold CV"
SCORE_COLUMN = f"{CV_LABEL} {METRIC_NAME} (%)"

def cv_wmape(pipeline, train):
    cv = KFold(n_splits=5, shuffle=True, random_state=322)
    pred = cross_val_predict(
        clone(pipeline),
        train[PREDICTORS],
        train[RESPONSE],
        cv=cv
    )
    return wmape(train[RESPONSE], pred)

# ----------------------------------------------------- slide formatting
def md_table(df, floatfmt=".2f", index=False):
    """Render a DataFrame as a Markdown table so it looks native in both
    revealjs and PowerPoint when embedded in the slides."""
    return Markdown(df.to_markdown(index=index, floatfmt=floatfmt))


def candidate_table(results, top=5):
    """Format a member's candidate-model results (columns: Candidate,
    LOOCV wMAPE) as a slide-ready table with the winner in bold."""
    res = results.sort_values(SCORE_COLUMN).head(top).reset_index(drop=True)
    res[SCORE_COLUMN] = res[SCORE_COLUMN].map("{:.2f}".format)
    res.loc[0] = [f"**{v}**" for v in res.loc[0]]
    return Markdown(res.to_markdown(index=False))

def add_cone_volume(x):
    x = np.asarray(x, dtype=float)
    d = x[:, 0]  # DO_BH
    h = x[:, 1]  # HT_TOT
    cone = ((np.pi * (d / 2) ** 2) * h) / 3
    return np.column_stack([x, cone])

