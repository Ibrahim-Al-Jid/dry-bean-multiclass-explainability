# Dry Bean Classification with Model Explainability

**English** | [العربية](README.ar.md)

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.1-1f6feb)
![SHAP](https://img.shields.io/badge/SHAP-0.49-8250df)
![Tests](https://img.shields.io/badge/tests-6%20passing-brightgreen)
![License](https://img.shields.io/badge/License-MIT-green)

A seven-class tabular classification project where the main question is not only "how accurate" but "why does the model decide this". It classifies dry beans from 16 shape measurements taken from grain images (UCI Dry Bean dataset, 13,611 grains), then explains the model with exact TreeSHAP, permutation importance and a correlation-aware grouped permutation importance.

The data has strongly correlated features (Area, Perimeter, ConvexArea and others carry almost the same information). That makes it a good test case: two common importance methods disagree here, and the project shows why and how to read them correctly.

## At a glance

| Item | Value |
| --- | --- |
| Task | Multiclass classification (7 bean types) |
| Dataset | UCI Dry Bean, 16 numeric features |
| Rows | 13,611 raw, 13,543 after removing 68 exact duplicates |
| Split | 80% train (10,834) / 20% test (2,709), stratified, seed 42 |
| Models compared | Dummy, logistic regression, RBF SVM, random forest, histogram gradient boosting, XGBoost |
| Explained model | XGBoost (exact TreeSHAP support) |
| Held-out accuracy / macro-F1 (XGBoost) | 0.921 / 0.932 |
| Best held-out macro-F1 | 0.935 (RBF SVM), within noise of the others |
| Hardest class | SIRA (F1 0.869); BOMBAY is perfect (F1 1.000) |
| SHAP additivity check | max error 9e-06 |
| Tests | 6 (pytest) |

## Results

### Model comparison

Model selection used 5-fold cross-validation on the training set only. The test set was used once, at the end, for all models.

| Model | CV macro-F1 (train) | Test accuracy | Test macro-F1 | Test log-loss |
| --- | --- | --- | --- | --- |
| Dummy (most frequent) | 0.059 | 0.262 | 0.059 | 26.61 |
| Logistic regression | 0.937 | 0.919 | 0.930 | 0.218 |
| RBF SVM | **0.944** | 0.924 | **0.935** | **0.212** |
| Random forest | 0.935 | 0.920 | 0.931 | 0.287 |
| Hist gradient boosting | 0.941 | 0.919 | 0.931 | 0.224 |
| XGBoost | 0.942 | 0.921 | 0.932 | 0.221 |

All five real models sit within 0.005 macro-F1 of each other on the test set. With 2,709 test rows that gap is inside the noise, so the table does not show a winner. The SVM leads slightly in both CV and test. XGBoost is the explained model because TreeSHAP gives exact attributions for trees, not because it scored highest. The dataset is largely separable by shape, and the remaining errors are between beans that look alike.

### Where the errors are

![Confusion matrix](results/figures/confusion_matrix.png)

The main confusions (true to predicted, test set): SIRA to DERMASON 54, DERMASON to SIRA 44, BARBUNYA to CALI 18, DERMASON to SEKER 11, SEKER to SIRA 10. Full per-class precision and recall are in `results/metrics.json`.

### Explanation 1: SHAP (global)

![SHAP by class](results/figures/shap_global_by_class.png)

Mean absolute SHAP over the test set, XGBoost. Top five features: Perimeter 0.564, Compactness 0.563, MinorAxisLength 0.549, ShapeFactor1 0.534, Area 0.488. The stacked bars show which classes each feature serves. Compactness is mostly about HOROZ and SEKER (1.85 and 1.07), Perimeter about DERMASON and BARBUNYA (1.19 and 1.09), MinorAxisLength about BOMBAY (1.19). Per-class numbers are in `results/shap_mean_abs_by_class.csv`.

![SHAP beeswarm for SIRA](results/figures/shap_beeswarm_hardest_class.png)

The beeswarm for the hardest class, SIRA, shows direction: a high Perimeter (red) pushes the prediction away from SIRA, and a low ShapeFactor1 (blue) pushes strongly away from it.

### Explanation 2: permutation importance gives a different ranking

| Rank | Single-feature permutation (macro-F1 drop) | Mean abs SHAP |
| --- | --- | --- |
| 1 | ShapeFactor4 (0.070) | Perimeter (0.564) |
| 2 | roundness (0.062) | Compactness (0.563) |
| 3 | Compactness (0.048) | MinorAxisLength (0.549) |
| 4 | Area (0.019) | ShapeFactor1 (0.534) |
| 5 | MinorAxisLength (0.015) | Area (0.488) |

Rank agreement between the two methods: Spearman 0.77. They disagree on the top spots for a clear reason. Perimeter, Area, ConvexArea, MajorAxisLength and EquivDiameter are almost copies of each other (they form one cluster at an average absolute Spearman correlation of 0.95 or more). Shuffle `Perimeter` alone and the model reads the same size from `Area`, so the score barely drops. SHAP splits credit among the copies in a different way.

### Explanation 3: grouped permutation importance fixes the correlation problem

Features are clustered by average-linkage on 1 minus the absolute Spearman correlation, cut at 0.95, then each cluster is shuffled together.

| Feature group | Macro-F1 drop |
| --- | --- |
| Area, Perimeter, MajorAxisLength, ConvexArea, EquivDiameter (size) | 0.323 |
| AspectRation, Eccentricity, Compactness, ShapeFactor3 (elongation) | 0.234 |
| MinorAxisLength, ShapeFactor1 | 0.155 |
| ShapeFactor4 | 0.070 |
| roundness | 0.062 |

The size group is the most important thing the model uses, even though no single member of it ranks first in single-feature permutation. This is the reading to trust for "what information does the model rely on".

### A single wrong prediction

![Local explanation](results/figures/local_explanation.png)

The most confident error on the test set: a SEKER bean predicted as BARBUNYA with probability 0.999 (true class 0.001). Perimeter, Solidity and ShapeFactor4 drive the call. Shape features alone cannot tell whether this grain is unusual or mislabelled, so it is a candidate for manual review rather than evidence about the model. Values per feature are in `results/local_explanation_misclassified.csv`.

### Does the explanation hold up? Retrain on the top features

XGBoost retrained with only the top-k features by SHAP, compared to random subsets of the same size (5 random draws each, test macro-F1):

| k | Top-k by SHAP | Random subsets (mean, min to max) |
| --- | --- | --- |
| 2 | 0.889 | 0.813 (0.700 to 0.888) |
| 3 | 0.920 | 0.894 (0.885 to 0.910) |
| 4 | 0.921 | 0.901 (0.892 to 0.918) |
| 6 | 0.916 | 0.923 (0.918 to 0.931) |
| 8 | 0.926 | 0.919 (0.897 to 0.932) |
| 16 (all) | 0.934 | |

With two to four features, the SHAP choice is at or near the top of the random range, so the ranking carries real information. From six features up there is no advantage over random picks, because the correlated copies make many subsets equivalent. Four SHAP-chosen features reach 0.921 against 0.934 with all 16. The all-features value here (0.934) differs slightly from the main table (0.932) because the columns are in a different order, which changes tree building a little.

## Limitations

* **One split, small gaps.** Differences between the five real models are within noise on 2,709 test rows. No claim of a best model is made.
* **SHAP and permutation importance explain the model, not the beans.** Both describe what this model uses. With correlated inputs, neither tells how much the underlying physical trait matters.
* **No hyperparameter search.** Models use reasonable fixed settings, not tuned values. A search could move scores by a few tenths of a point.
* **The random-subset control has 5 draws per size.** It shows the range, not a significance test.
* **Features come from images already processed by the dataset authors.** The project does not use the images. Real-world accuracy depends on how comparable the measurement process is.

## Project structure

```
data/                dry_bean.csv.gz (UCI Dry Bean, converted from the ARFF file)
src/bean_explain/    data.py, models.py, explain.py, run.py
tests/               6 pytest tests
results/             metrics.json, tables and figures
docs/                social preview image
```

## Run it

```bash
pip install -r requirements.txt
python -m pytest                              # 6 tests
PYTHONPATH=src python -m bean_explain.run     # about 2 minutes, rewrites results/
```

Seeds are fixed. The run needs `xgboost` below version 3 because SHAP's tree explainer does not yet parse the multiclass `base_score` format that XGBoost 3 writes.

## Data and citation

UCI Machine Learning Repository, Dry Bean Dataset, licensed CC BY 4.0. Koklu, M. and Ozkan, I.A. (2020). Multiclass classification of dry beans using computer vision and machine learning techniques. Computers and Electronics in Agriculture, 174, 105507.

## License

Code under MIT, see [LICENSE](LICENSE). The dataset keeps its own CC BY 4.0 license.
