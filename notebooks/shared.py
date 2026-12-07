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
from sklearn.model_selection import LeaveOneOut, cross_val_predict

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "sample_data.csv"
SPLIT_FILE = ROOT / "data" / "split.csv"
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)

# ------------------------------------------------------ variable roles
RESPONSE = "y"
NUMERIC = ["x1", "x2"]
CATEGORICAL = ["x3"]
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
METRIC_NAME = "MAE"


def mae(y_true, y_pred):
    """Mean absolute error: the team's performance metric."""
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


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
def loocv_mae(pipeline, train):
    """Leave-one-out CV MAE on the training set (used *within* a notebook
    to tune a member's model without touching the selection set)."""
    pred = cross_val_predict(clone(pipeline), train[PREDICTORS], train[RESPONSE],
                             cv=LeaveOneOut())
    return mae(train[RESPONSE], pred)


# ----------------------------------------------------- slide formatting
def md_table(df, floatfmt=".2f", index=False):
    """Render a DataFrame as a Markdown table so it looks native in both
    revealjs and PowerPoint when embedded in the slides."""
    return Markdown(df.to_markdown(index=index, floatfmt=floatfmt))


def candidate_table(results, top=5):
    """Format a member's candidate-model results (columns: Candidate,
    LOOCV MAE) as a slide-ready table with the winner in bold."""
    res = results.sort_values(f"LOOCV {METRIC_NAME}").head(top).reset_index(drop=True)
    res[f"LOOCV {METRIC_NAME}"] = res[f"LOOCV {METRIC_NAME}"].map("{:.2f}".format)
    res.loc[0] = [f"**{v}**" for v in res.loc[0]]
    return Markdown(res.to_markdown(index=False))
