
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import shap
import pandas as pd
import numpy as np
import base64

def train_delay_model(df, features, target, test_size=0.25, random_state=42):
    X = df[features].fillna(0)
    y = df[target].fillna(0)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y if len(set(y))>1 else None)
    clf = RandomForestClassifier(n_estimators=100, random_state=random_state)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    probs = clf.predict_proba(X_test)[:,1] if hasattr(clf,"predict_proba") else None
    metrics = {
        "accuracy": accuracy_score(y_test, preds),
        "f1": f1_score(y_test, preds, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probs) if probs is not None else 0.0
    }
    return {"estimator":clf, "metrics":metrics, "X_train":X_train, "X_test":X_test, "y_test":y_test, "features":features}

def explain_with_shap(estimator, X_train, X_test, features):
    # Create SHAP explainer and return HTML
    explainer = shap.TreeExplainer(estimator)
    shap_values = explainer.shap_values(X_test)
    # shap.force_plot requires JS in HTML; we'll use waterfall or summary_plot to HTML via shap.plots
    try:
        import matplotlib
        matplotlib.use("Agg")
    except Exception:
        pass
    # create summary plot and return as HTML string
    import io, base64
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8,6))
    shap.summary_plot(shap_values, X_test, show=False)
    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format="png", dpi=150)
    plt.close()
    img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    html = f"<img src='data:image/png;base64,{img_b64}'/>"
    return html
