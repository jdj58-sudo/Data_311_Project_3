
# Quantifying Forest Biomass and Uncertainty for Resilient North Coast Microgrids


# 1. Background & Regional Context

The North Coast of California—historically rooted in timber, early ecological innovation (such as the late 80s–90s Shatz Tree Farm in Maple Creek and Cal Poly Humboldt’s solar-hydrogen Marine Lab), and transit initiatives—faces an urgent intersection of wildfire risk and energy insecurity.

- The Energy Transition: Interior and tribal communities face frequent grid shutoffs and wildfire threats. Developing localized microgrids allows these communities to transition from passive energy consumers to resilient prosumers (producing and managing their own power, where solar systems eventually pay for themselves).

- The Biomass Dilemma: Current wood waste management often relies on facilities like the Humboldt Sawmill Company Cogeneration Power Plant. While burning mill and forest waste removes wildfire fuel, biomass combustion emits more $\(CO_{2}\)$ per unit of electricity than coal, introduces local air-quality health hazards, and operates on thin economic margins.

- The Cascading Use Principle: Rather than burning raw timber or letting slash rot and release $\(CO_{2}\)$, forest products should follow a cascading lifecycle: high-value trunks go to timber/lumber, while non-merchantable waste (branches, thinning slash) is diverted to combined heat and power (CHP), biochar, or secondary products before final energy recovery.

# 2. Core Problem Statement

To safely thin forests for wildfire resilience and supply localized bio-energy or cascading-use facilities without over-harvesting, land managers need accurate estimates of available wood waste. Currently, predicting tree weight and separating merchantable timber (trunks) from residual biomass (branches/tops) carries high uncertainty—especially when scaling from individual trees to entire forest stands.

# 3. Data & Forestry Variables

To train a model that predicts total tree weight and waste fraction, the dataset relies on ground-truth destructive sampling paired with physical tree metrics:

- Biometric Inputs: Diameter at Breast Height (DBH), tree height, circumference, trunk deviation/taper, and tree species.

- Moisture & Mass: Bone-dry weight and dehydration time (critical because wet wood severely degrades combustion and processing efficiency).

- Stand Age Dynamics (Young vs. Old Growth):
  - Research Question: How do structural differences between young-growth (dense, uniform, higher branch-to-trunk ratios) and old-growth trees (massive trunks, complex canopies, rot/hollows) skew the dataset?
  - Goal: Establish clear classifications for young vs. old growth to isolate how stand age alters the trunk-to-waste ratio, preventing old-growth outliers from biasing estimates of harvestable thinning waste.

# 4. Remote Sensing Integration (Optional)

Field measurements cannot scale across rugged North Coast terrain. To bridge individual tree data to landscape-level supply:
- Utilize a Canopy Height Model (CHM) trained on NAIP (National Agriculture Imagery Program) aerial imagery to extract tree heights and crown spreads remotely.
- Map these remote sensing features back to the biometric weight model to estimate stand-level biomass across proposed microgrid zones.

# 5. Modeling Strategy & Uncertainty Quantification (Goal)

Predicting a single average weight per tree fails in operational supply chains because a forest stand is a distribution of individual trees, not a collection of "average" trees.
- Capturing Prediction Bounds: Instead of relying solely on standard Mean Squared Error (MSE) for point predictions, implement Pinball Loss (Quantile Regression) to generate upper and lower confidence bounds (prediction intervals) for a tree's weight given its DBH and height.
- Asymmetric Cost & Supply-Side WMAPE: Adapt Weighted Mean Absolute Percentage Error (WMAPE) from a traditional demand-forecasting metric into a supply-side penalty function:
 - Overestimating biomass leads to excess transport/storage costs or unfulfilled energy targets.
 - Underestimating biomass (the worse operational penalty) causes processing facilities or microgrid generators to sit idle due to feedstock shortages.
 - The model will evaluate error both in absolute mass (lbs/tons off) and asymmetric percentage loss to protect facility uptime.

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
