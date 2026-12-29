import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")                                  # save to file, no window
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

CLASSES = ["setosa", "versicolor", "virginica"]

if __name__ == "__main__":
    train, test = (pd.read_csv(f"data/processed/{s}.csv") for s in ("train", "test"))
    X, y = train.drop(columns="target"), train["target"]
    Xt, yt = test.drop(columns="target"), test["target"]
    model = LogisticRegression(max_iter=1000, random_state=42).fit(X, y)
    P = model.predict_proba(Xt)                        # class probabilities, shape (45, 3)
    auc = roc_auc_score(yt, P, multi_class="ovr")
    Path("models").mkdir(exist_ok=True)
    joblib.dump(model, "models/model.joblib")
    Path("metrics.json").write_text(json.dumps({"roc_auc": round(auc, 4)}) + "\n")

    # ---- ROC plot ----
    plt.figure(figsize=(5, 5))
    for k, name in enumerate(CLASSES):
        fpr, tpr, _ = roc_curve(yt == k, P[:, k])
        plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(yt == k, P[:, k]):.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=0.8, label="random")
    plt.xlabel("False positive rate [-]"); plt.ylabel("True positive rate [-]")
    plt.title(f"ROC, mean AUC = {auc:.4f}"); plt.grid(alpha=0.3); plt.legend(loc="lower right")
    plt.savefig("roc.png", dpi=120, bbox_inches="tight")
    print(f"ROC AUC = {auc:.4f}")
