"""``PYTHONPATH=src python -m bean_explain.run`` writes results/ and figures."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score, log_loss)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from . import data as D
from . import explain as E
from . import models as M

ROOT = Path(__file__).resolve().parents[2]
RES, FIG = ROOT / "results", ROOT / "results" / "figures"
SEED = 42


def main():
    RES.mkdir(exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    out: dict = {}
    raw = D.load()
    df, n_dup = D.drop_duplicates(raw)
    X, y, le = D.xy(df)
    classes = list(le.classes_)
    Xtr, Xte, ytr, yte = D.split(X, y, 0.2, SEED)
    out["data"] = {"raw_rows": len(raw), "duplicates_dropped": n_dup, "rows_used": len(df),
                   "features": X.shape[1], "classes": classes,
                   "class_counts": {c: int((y == i).sum()) for i, c in enumerate(classes)},
                   "train_rows": len(Xtr), "test_rows": len(Xte)}

    # 1. Model selection: 5-fold CV on train only
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    cv = {}
    for name, est in M.candidates(SEED).items():
        pred = cross_val_predict(clone(est), Xtr, ytr, cv=skf)
        cv[name] = {"accuracy": round(accuracy_score(ytr, pred), 4),
                    "macro_f1": round(f1_score(ytr, pred, average="macro"), 4)}
    out["cv_train"] = cv
    # Pick the best non-dummy by macro-F1 among tree models (needed for exact TreeSHAP) and overall
    best_overall = max((k for k in cv if not k.startswith("Dummy")), key=lambda k: cv[k]["macro_f1"])
    out["best_cv_overall"] = best_overall

    # 2. Held-out test for all models
    test = {}
    fitted = {}
    for name, est in M.candidates(SEED).items():
        m = clone(est).fit(Xtr, ytr)
        fitted[name] = m
        p = m.predict(Xte)
        row = {"accuracy": accuracy_score(yte, p), "balanced_accuracy": balanced_accuracy_score(yte, p),
               "macro_f1": f1_score(yte, p, average="macro")}
        if hasattr(m, "predict_proba"):
            row["log_loss"] = log_loss(yte, m.predict_proba(Xte), labels=list(range(len(classes))))
        test[name] = {k: round(float(v), 4) for k, v in row.items()}
    out["test"] = test
    pd.DataFrame(test).T.to_csv(RES / "model_comparison_test.csv")

    # 3. Explain the XGBoost model (exact TreeSHAP). It is a tree model, so shap.TreeExplainer is exact.
    name = "XGBoost"
    model = fitted[name]
    out["explained_model"] = name
    pred = model.predict(Xte)
    rep = classification_report(yte, pred, target_names=classes, output_dict=True, digits=4)
    out["per_class_test"] = {c: {k: round(rep[c][k], 4) for k in ("precision", "recall", "f1-score")} | {"support": int(rep[c]["support"])} for c in classes}
    cm = confusion_matrix(yte, pred)
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(RES / "confusion_matrix.csv")
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax, xticks_rotation=45, colorbar=False, cmap="Blues")
    ax.set_title(f"{name}: held-out confusion matrix"); fig.tight_layout()
    fig.savefig(FIG / "confusion_matrix.png", dpi=140); plt.close(fig)
    off = cm.copy(); np.fill_diagonal(off, 0)
    pairs = sorted(((classes[i], classes[j], int(off[i, j])) for i in range(len(classes)) for j in range(len(classes)) if off[i, j]),
                   key=lambda t: -t[2])[:5]
    out["top_confusions_true_pred_count"] = pairs

    # 3a. Permutation importance on the test set (macro-F1), single features
    pi = permutation_importance(model, Xte, yte, scoring="f1_macro", n_repeats=10, random_state=SEED, n_jobs=1)
    pi_df = pd.DataFrame({"feature": X.columns, "macro_f1_drop_mean": pi.importances_mean, "sd": pi.importances_std}) \
        .sort_values("macro_f1_drop_mean", ascending=False).reset_index(drop=True)
    pi_df.to_csv(RES / "permutation_importance.csv", index=False)

    # 3b. Grouped permutation importance for correlated features
    groups = E.correlation_groups(Xtr, 0.95)
    gp = E.grouped_permutation_importance(model, Xte, yte, groups, n_repeats=10, seed=SEED)
    gp.to_csv(RES / "grouped_permutation_importance.csv", index=False)
    out["correlated_groups_rho_ge_0.95"] = [g for g in groups if len(g) > 1]

    # 3c. SHAP
    expl = shap.TreeExplainer(model)
    sv = E.shap_values_3d(expl, Xte)
    margin = model.predict(Xte, output_margin=True)
    out["shap_additivity_max_abs_error"] = round(E.additivity_error(expl, sv, margin), 6)
    gt = E.global_shap_table(sv, X.columns, classes)
    gt["mean_over_classes"] = gt.mean(axis=1)
    gt.sort_values("mean_over_classes", ascending=False).round(4).to_csv(RES / "shap_mean_abs_by_class.csv")
    shap_rank = gt["mean_over_classes"].rank(ascending=False)
    perm_rank = pi_df.set_index("feature")["macro_f1_drop_mean"].reindex(X.columns).rank(ascending=False)
    out["rank_agreement_shap_vs_permutation_spearman"] = round(float(spearmanr(shap_rank, perm_rank).statistic), 3)
    top_shap = gt["mean_over_classes"].sort_values(ascending=False)
    out["top5_shap"] = {k: round(float(v), 3) for k, v in top_shap.head(5).items()}
    out["top5_permutation"] = {r.feature: round(float(r.macro_f1_drop_mean), 4) for r in pi_df.head(5).itertuples()}
    out["top5_grouped_permutation"] = {r.group: round(float(r.macro_f1_drop_mean), 4) for r in gp.head(5).itertuples()}

    # Bar figure: SHAP stacked by class
    order = top_shap.index[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    left = np.zeros(len(order))
    cmap = plt.get_cmap("tab10")
    for k, c in enumerate(classes):
        vals = gt.loc[order, c].values
        ax.barh(order, vals, left=left, color=cmap(k), label=c); left += vals
    ax.set(xlabel="mean |SHAP| (log-odds), stacked by class", title="XGBoost: global feature impact")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(FIG / "shap_global_by_class.png", dpi=140); plt.close(fig)

    # Beeswarm for the hardest class (lowest F1)
    hardest = min(classes, key=lambda c: out["per_class_test"][c]["f1-score"])
    out["hardest_class"] = hardest
    k = classes.index(hardest)
    plt.figure(figsize=(8, 6))
    shap.summary_plot(sv[:, :, k], Xte, show=False, max_display=12)
    plt.title(f"SHAP values for class {hardest}"); plt.tight_layout()
    plt.savefig(FIG / "shap_beeswarm_hardest_class.png", dpi=140); plt.close()

    # Permutation figure
    fig, ax = plt.subplots(figsize=(8, 5.5))
    t = pi_df.head(12)[::-1]
    ax.barh(t["feature"], t["macro_f1_drop_mean"], xerr=t["sd"], color="#1f6feb")
    ax.set(xlabel="Drop in held-out macro-F1 when shuffled", title="Permutation importance (single features)")
    fig.tight_layout(); fig.savefig(FIG / "permutation_importance.png", dpi=140); plt.close(fig)

    # 3d. Local explanation: the most confident wrong prediction
    proba = model.predict_proba(Xte)
    wrong = np.where(pred != yte)[0]
    if len(wrong):
        i = wrong[np.argmax(proba[wrong, pred[wrong]])]
        tc, pc = int(yte[i]), int(pred[i])
        loc = pd.DataFrame({"feature": X.columns, "value": Xte.iloc[i].values,
                            "shap_toward_predicted": sv[i, :, pc], "shap_toward_true": sv[i, :, tc]})
        loc["net_for_predicted_over_true"] = loc["shap_toward_predicted"] - loc["shap_toward_true"]
        loc = loc.reindex(loc["net_for_predicted_over_true"].abs().sort_values(ascending=False).index).round(4)
        loc.to_csv(RES / "local_explanation_misclassified.csv", index=False)
        out["local_example"] = {"true": classes[tc], "predicted": classes[pc],
                                "predicted_probability": round(float(proba[i, pc]), 3),
                                "true_class_probability": round(float(proba[i, tc]), 3),
                                "top_drivers": loc.head(3)["feature"].tolist()}
        t = loc.head(8)[::-1]
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ax.barh(t["feature"], t["net_for_predicted_over_true"], color=["#d1242f" if v > 0 else "#1f6feb" for v in t["net_for_predicted_over_true"]])
        ax.axvline(0, color="gray")
        ax.set(xlabel=f"SHAP push toward {classes[pc]} (red) vs {classes[tc]} (blue)",
               title=f"One wrong prediction: true {classes[tc]}, predicted {classes[pc]}")
        fig.tight_layout(); fig.savefig(FIG / "local_explanation.png", dpi=140); plt.close(fig)

    # 4. Does the explanation hold up? Retrain on the top-k features by SHAP and compare.
    ranked = list(top_shap.index)
    sweep = {}
    for kf in (2, 3, 4, 6, 8, 16):
        cols = ranked[:kf]
        m = clone(M.candidates(SEED)[name]).fit(Xtr[cols], ytr)
        sweep[kf] = {"features": cols if kf <= 8 else "all", "macro_f1": round(float(f1_score(yte, m.predict(Xte[cols]), average="macro")), 4)}
    out["top_k_shap_retrain"] = sweep
    # Control: random subsets of the same sizes
    rng = np.random.default_rng(SEED)
    ctrl = {}
    for kf in (2, 3, 4, 6, 8):
        vals = []
        for _ in range(5):
            cols = list(rng.choice(X.columns, kf, replace=False))
            m = clone(M.candidates(SEED)[name]).fit(Xtr[cols], ytr)
            vals.append(f1_score(yte, m.predict(Xte[cols]), average="macro"))
        ctrl[kf] = {"mean": round(float(np.mean(vals)), 4), "min": round(float(np.min(vals)), 4), "max": round(float(np.max(vals)), 4)}
    out["random_k_control_5_draws"] = ctrl

    json.dump(out, open(RES / "metrics.json", "w"), indent=2, default=float)
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
