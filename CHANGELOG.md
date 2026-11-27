# Changelog

**English** | [العربية](CHANGELOG.ar.md)

## [1.0.0] - 2026-11-27

First release.

### Added
- UCI Dry Bean loader with exact-duplicate removal (68 rows) and stratified split.
- Six models compared by 5-fold CV on the training set, then one pass on the held-out test set.
- Exact TreeSHAP for XGBoost: global, per class, beeswarm, and a local explanation of the most confident error, with a local-accuracy check.
- Single-feature permutation importance and a correlation-aware grouped permutation importance.
- Top-k feature retraining test against random subsets of the same size.
- 6 pytest tests, bilingual README, results folder with metrics, tables and figures.
