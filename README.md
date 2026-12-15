# College Placement Analysis

Exploratory data analysis and machine-learning classification on a
10,000-row college placement dataset — including an audit of why the model
performs suspiciously well.

**Author:** Ada Chinda · [Portfolio](https://nyxkings.github.io/ada-chinda/) ·
[GitHub](https://github.com/nyxkings) ·
[LinkedIn](https://www.linkedin.com/in/ada-chinda-455466264/)

## Question

Which student characteristics are associated with placement in this dataset,
and can placement be predicted from those characteristics?

## Data

`CollegePlacement.csv` contains 10,000 rows and 10 columns. The file matches
the Kaggle
[College Student Placement Factors Dataset](https://www.kaggle.com/datasets/sahilislam007/college-student-placement-factors-dataset)
by Sahil Islam007 (MIT licence), which its creator describes as a **synthetic**
dataset generated for education and machine-learning experimentation.

> Because the data are synthetic, every finding below describes patterns in
> this generated dataset. Nothing here is evidence about real students, real
> colleges, or what causes a real graduate to be hired.

| Column | Description |
|---|---|
| `College_ID` | College identifier, CLG0001–CLG0100 (100 colleges across 10,000 rows) |
| `IQ` | IQ score |
| `Prev_Sem_Result` | Previous-semester result, 5.0–10.0 |
| `CGPA` | Cumulative GPA, roughly 5–10 (249 rows exceed 10; kept as supplied) |
| `Academic_Performance` | Academic rating, 1–10 |
| `Internship_Experience` | Yes/No |
| `Extra_Curricular_Score` | 0–10 |
| `Communication_Skills` | 1–10 |
| `Projects_Completed` | 0–5 |
| `Placement` | Target: Yes (placed) / No (not placed); 16.59% placed |

## Method

1. **Data-quality checks** — missing values, duplicates, identifier behaviour
   and value ranges before any analysis.
2. **Exploratory analysis** — group comparisons, placement rates by variable,
   and correlations, looking at *how* associations behave, not just their size.
3. **Model comparison** — majority-class baseline, logistic regression and a
   random forest, evaluated on a stratified held-out test set (8,000 train /
   2,000 test, fixed seed) using accuracy, balanced accuracy, ROC-AUC and
   precision–recall AUC. `College_ID` is excluded because it identifies a
   college, not a student.
4. **Model audit** — when tree-based models separated the test set almost
   perfectly, a shallow decision tree was used to investigate why, instead of
   reporting the headline score at face value.

## Key findings

- Placed rows average higher communication skills (7.66 vs 5.14), CGPA
  (8.59 vs 7.32), IQ (109.1 vs 97.6) and projects completed (3.35 vs 2.35).
- The associations are **sharp thresholds**, not smooth gradients. Placement
  rises from about 6% at communication skills of 7 or below to about 39% at
  8 or above, and from about 2% with fewer than 2 projects to about 24% with
  2 or more.

![Placement rate thresholds](images/placement_rate_thresholds.svg)

- Internship experience, academic performance and extracurricular score show
  almost no association with placement in the generated data (16.32% placed
  with an internship vs 16.77% without). This reflects the synthetic
  generation process; it is not evidence about real internships.
- CGPA and previous-semester result are near-duplicates (r = 0.98), so a model
  using both mostly counts one signal twice.

![Correlation heatmap](images/correlation_heatmap.svg)

## Model results (held-out test set, 2,000 rows)

| Model | Accuracy | Balanced accuracy | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| Majority baseline | 0.834 | 0.500 | 0.500 | 0.166 |
| Logistic regression | 0.868 | 0.865 | 0.946 | 0.780 |
| Random forest | 0.999 | 0.996 | 1.000 | 1.000 |

![Random-forest feature importance](images/feature_importance.svg)

## The audit: why the model is "too good"

Near-perfect performance on a human outcome is a warning sign. A depth-4
decision tree trained only on the training split also scored 100% on the test
set, splitting on the same thresholds found in exploration. That led to a
simple candidate rule — placed when at least three of these four conditions
hold:

- communication skills at least 8
- IQ above 110
- CGPA above 8
- at least 2 projects completed

Verified as a post-hoc audit, that rule reproduces `Placement` on **all
10,000 rows**. The synthetic outcome is a deterministic function of four
thresholded features, so the models are recovering the generation rule, not
learning anything about real hiring. Reporting "99.9% accurate placement
prediction" without this audit would be misleading.

## Limitations

- The dataset is synthetic; its rules were chosen by its creator and must not
  be generalised to real students or employers.
- Model performance measures rule recovery, not real predictive skill. Real
  placement data would be far messier.
- Data-quality issues remain as supplied: CGPA values above 10, and
  `College_ID` identifying colleges rather than students.
- No fairness, causal or policy conclusion can be drawn from this analysis.

## How to run

```bash
git clone https://github.com/nyxkings/CollegePlacementAnalysis.git
cd CollegePlacementAnalysis
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook placement_analysis.ipynb
```

Run the notebook from top to bottom. It loads `CollegePlacement.csv` with a
relative path, uses fixed random seeds, and regenerates the charts in
`images/`.

## Repository contents

- `placement_analysis.ipynb` — the full analysis, with findings and limitations
- `CollegePlacement.csv` — the dataset (synthetic, MIT licence, source above)
- `images/` — charts generated by the notebook
- `requirements.txt` — Python dependencies
