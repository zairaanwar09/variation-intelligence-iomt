import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance

try:
    from lime.lime_tabular import LimeTabularExplainer
    HAS_LIME = True
except Exception:
    HAS_LIME = False

LABEL_NAMES = ["Normal", "Abnormal", "Attack"]


def _plot_lime(weights, pred_class, confidence, true_class, idx, save_path):
    items = sorted(weights.items(), key=lambda x: abs(x[1]), reverse=True)
    feats = [k for k, _ in items][::-1]
    vals = [v for _, v in items][::-1]
    colors = ["#e74c3c" if v > 0 else "#3498db" for v in vals]

    plt.figure(figsize=(9, 5))
    plt.barh(feats, vals, color=colors, edgecolor="black", linewidth=0.4)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("LIME coefficient")
    correct = "✓ Correct" if pred_class == true_class else "✗ Wrong"
    plt.title(
        f"LIME Explanation — Sample #{idx}  [{correct}]\n"
        f"True: {LABEL_NAMES[true_class]} | Pred: {LABEL_NAMES[pred_class]} | Conf: {confidence:.1%}"
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def _plot_global_importance(model, X_test, y_test, feature_names, save_path):
    subset = X_test
    if len(X_test) > 1000:
        subset = X_test.sample(1000, random_state=42)

    result = permutation_importance(
        model, subset, y_test.loc[subset.index],
        n_repeats=5, random_state=42, scoring="accuracy"
    )

    imp = result.importances_mean
    idx = np.argsort(imp)[::-1][:20]

    plt.figure(figsize=(10, 5))
    plt.bar(
        range(len(idx)),
        imp[idx],
        yerr=result.importances_std[idx],
        color="#3498db",
        edgecolor="black",
        linewidth=0.4
    )
    plt.xticks(range(len(idx)), [feature_names[i] for i in idx], rotation=45, ha="right")
    plt.ylabel("Mean accuracy drop")
    plt.title("Global Feature Importance")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"  Global importance saved → {save_path}")
    print("\n  Top 10 most important features:")
    for rank, i in enumerate(idx[:10], 1):
        print(f"    {rank:>2}. {feature_names[i]:30s}  {imp[i]:.4f}")


def explain_model(model, X_test, y_test, X_train, n_explain=6):
    if not HAS_LIME:
        print("\n LIME is not installed. Run: pip install lime")
        return

    print("\n" + "=" * 60)
    print("   LIME EXPLAINABILITY ANALYSIS")
    print("=" * 60)

    explainer = LimeTabularExplainer(
        training_data=X_train.values,
        feature_names=list(X_train.columns),
        class_names=LABEL_NAMES,
        mode="classification",
        discretize_continuous=True,
        random_state=42
    )

    y_arr = np.array(y_test)
    y_pred_all = model.predict(X_test)

    # one sample per class + one wrong sample
    indices = []
    for cls in range(3):
        cls_idx = np.where(y_arr == cls)[0]
        if len(cls_idx) > 0:
            indices.append(cls_idx[0])

    wrong = np.where(y_arr != y_pred_all)[0]
    for w in wrong:
        if w not in indices:
            indices.append(w)
            break

    indices = indices[:n_explain]

    for i, idx in enumerate(indices):
        instance = X_test.iloc[idx].values
        true_label = int(y_arr[idx])

        exp = explainer.explain_instance(
            instance,
            model.predict_proba,
            num_features=min(10, X_test.shape[1])
        )

        pred_label = int(np.argmax(model.predict_proba(instance.reshape(1, -1))[0]))
        conf = float(model.predict_proba(instance.reshape(1, -1))[0][pred_label])

        weights = dict(exp.as_list(label=pred_label))
        print(
            f"  Sample {i+1} (row {idx:>4})  "
            f"True: {LABEL_NAMES[true_label]:18s}  "
            f"Pred: {LABEL_NAMES[pred_label]:18s}  "
            f"Conf: {conf:.1%}  "
            f"{'✓' if pred_label == true_label else '✗'}"
        )

        top3 = list(weights.items())[:3]
        print("           Top features: " + ", ".join([f"{f}({v:+.3f})" for f, v in top3]))

        _plot_lime(
            weights, pred_label, conf, true_label, idx,
            f"results/lime_sample_{i+1}.png"
        )

    print(f"\n  LIME plots saved → results/lime_sample_1.png … results/lime_sample_{len(indices)}.png")

    os.makedirs("results", exist_ok=True)
    _plot_global_importance(
        model, X_test, y_test, list(X_test.columns),
        "results/global_feature_importance.png"
    )

    print("\n   Explanation Summary:")
    print(f"{'Sample':>8}  {'True':20}  {'Predicted':20}  {'Confidence':>10}  {'Match':6}  {'Top Feature'}")
    print("-" * 90)
    for idx in indices:
        p = int(y_pred_all[idx])
        c = float(model.predict_proba(X_test.iloc[idx].values.reshape(1, -1))[0][p])
        top_feature = list(explainer.explain_instance(X_test.iloc[idx].values, model.predict_proba).as_list(label=p))[0][0]
        print(f"{idx:>8}  {LABEL_NAMES[y_arr[idx]]:20}  {LABEL_NAMES[p]:20}  {c:10.2%}  {'✓' if p == y_arr[idx] else '✗':6}  {top_feature}")