"""
Handwritten Digit Recognition
-----------------------------
Trains and compares machine learning models, including a neural network,
that recognise handwritten digits (0-9) from 8x8 grayscale images
(UCI Optical Recognition of Handwritten Digits dataset, bundled with scikit-learn).

Steps:
  1. Load the images and look at samples
  2. Visualise the data in 2D with PCA and t-SNE
  3. Compare 5 models with 5-fold cross-validation
  4. Tune the best model with GridSearchCV
  5. Evaluate on the held-out test set, inspect mistakes, save the model

Run:  python train.py
"""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RANDOM_STATE = 42
OUT = Path(__file__).parent
IMG = OUT / "images"
IMG.mkdir(exist_ok=True)


def show_samples(images, labels):
    fig, axes = plt.subplots(2, 10, figsize=(10, 2.6))
    for ax, img, lab in zip(axes.ravel(), images, labels):
        ax.imshow(img, cmap="gray_r")
        ax.set_title(str(lab))
        ax.axis("off")
    fig.suptitle("Sample 8x8 handwritten digits")
    plt.tight_layout()
    plt.savefig(IMG / "sample_digits.png", dpi=120)
    plt.close()


def visualise_2d(X, y):
    X_scaled = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(X_scaled)
    tsne = TSNE(n_components=2, random_state=RANDOM_STATE, init="pca").fit_transform(X_scaled)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, emb, title in [(axes[0], pca, "PCA"), (axes[1], tsne, "t-SNE")]:
        sc = ax.scatter(emb[:, 0], emb[:, 1], c=y, cmap="tab10", s=8)
        ax.set_title(f"{title}: 64 pixels projected to 2D")
        ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(sc, ax=axes, ticks=range(10), label="Digit")
    plt.savefig(IMG / "pca_tsne.png", dpi=120, bbox_inches="tight")
    plt.close()

    # How much variance do principal components keep?
    full = PCA(random_state=RANDOM_STATE).fit(X_scaled)
    cum = np.cumsum(full.explained_variance_ratio_)
    n95 = int(np.argmax(cum >= 0.95) + 1)
    print(f"PCA: {n95} of 64 components keep 95% of the variance")
    return n95


def compare_models(X_train, y_train):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=5000),
        "K-Nearest Neighbors": KNeighborsClassifier(),
        "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE),
        "SVM (RBF)": SVC(random_state=RANDOM_STATE),
        "Neural Network (MLP)": MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=1000,
                                              random_state=RANDOM_STATE),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, model in models.items():
        pipe = Pipeline([("scaler", StandardScaler()), ("model", model)])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
        rows.append({"Model": name, "CV accuracy (mean)": scores.mean(), "CV accuracy (std)": scores.std()})
        print(f"{name:22s} accuracy = {scores.mean():.4f} ± {scores.std():.4f}")
    return pd.DataFrame(rows).sort_values("CV accuracy (mean)", ascending=False).reset_index(drop=True)


def plot_comparison(results):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(results["Model"][::-1], results["CV accuracy (mean)"][::-1],
            xerr=results["CV accuracy (std)"][::-1], color="#2E86AB")
    ax.set_xlim(0.9, 1.0)
    ax.set_xlabel("5-fold cross-validated accuracy")
    ax.set_title("Model comparison")
    plt.tight_layout()
    plt.savefig(IMG / "model_comparison.png", dpi=120)
    plt.close()


def tune_svm(X_train, y_train):
    pipe = Pipeline([("scaler", StandardScaler()), ("model", SVC(random_state=RANDOM_STATE))])
    grid = {"model__C": [1, 5, 10, 50], "model__gamma": ["scale", 0.01, 0.005, 0.001]}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(pipe, grid, cv=cv, scoring="accuracy", n_jobs=-1)
    search.fit(X_train, y_train)
    print("Best params:", search.best_params_, "| CV accuracy:", round(search.best_score_, 4))
    return search


def evaluate(model, X_test, y_test, img_test):
    pred = model.predict(X_test)
    print(classification_report(y_test, pred, digits=3))

    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, cmap="Blues", ax=ax, colorbar=False)
    ax.set_title("Confusion matrix (test set)")
    plt.tight_layout()
    plt.savefig(IMG / "confusion_matrix.png", dpi=120)
    plt.close()

    wrong = np.where(pred != y_test)[0]
    if len(wrong):
        n = min(len(wrong), 10)
        fig, axes = plt.subplots(1, n, figsize=(1.3 * n, 2))
        axes = np.atleast_1d(axes)
        for ax, i in zip(axes, wrong[:n]):
            ax.imshow(img_test[i], cmap="gray_r")
            ax.set_title(f"true {y_test[i]}\npred {pred[i]}", fontsize=9, color="#D1495B")
            ax.axis("off")
        fig.suptitle("Digits the model got wrong")
        plt.tight_layout()
        plt.savefig(IMG / "misclassified.png", dpi=120)
        plt.close()

    return {
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "macro_f1": round(float(f1_score(y_test, pred, average="macro")), 4),
        "test_images": int(len(y_test)),
        "errors": int(len(wrong)),
    }


def main():
    digits = load_digits()
    X, y, images = digits.data, digits.target, digits.images
    print("Images:", X.shape[0], "| pixels per image:", X.shape[1])
    show_samples(images, y)
    n95 = visualise_2d(X, y)

    X_train, X_test, y_train, y_test, img_train, img_test = train_test_split(
        X, y, images, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    print("\n== Model comparison (5-fold CV on training set) ==")
    results = compare_models(X_train, y_train)
    plot_comparison(results)
    results.to_csv(OUT / "model_comparison.csv", index=False)

    print("\n== Hyperparameter tuning (SVM) ==")
    search = tune_svm(X_train, y_train)

    print("\n== Test set evaluation ==")
    metrics = evaluate(search.best_estimator_, X_test, y_test, img_test)
    metrics["best_params"] = search.best_params_
    metrics["pca_components_for_95pct_variance"] = n95
    print(json.dumps(metrics, indent=2))
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))

    joblib.dump(search.best_estimator_, OUT / "model.joblib")
    print("\nSaved model to model.joblib  (use predict.py to read your own handwriting)")


if __name__ == "__main__":
    main()
