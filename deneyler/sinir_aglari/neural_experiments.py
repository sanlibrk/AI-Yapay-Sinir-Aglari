"""ADALINE, MADALINE Rule I and held-out MLP classification demonstrations."""
import argparse
import json
from pathlib import Path
import numpy as np


def sign(x):
    return np.where(x >= 0, 1, -1)


def adaline(x, y, rate=0.1, epochs=30):
    """Sequential LMS: update proportional to target minus linear net."""
    x = np.column_stack((np.ones(len(x)), x))
    w = np.zeros(x.shape[1])
    history = []
    for _ in range(epochs):
        for a, t in zip(x, y):
            w += rate * (t - a @ w) * a
        history.append(float(np.mean((y - x @ w) ** 2)))
    return w, x @ w, history


def madaline(x, y, rate=0.25, epochs=100):
    """Rule I, bipolar targets, two hidden ADALINEs and fixed OR output."""
    x = np.column_stack((np.ones(len(x)), x))
    w = np.array([[-0.2, 0.10, -0.05], [-0.2, -0.05, 0.10]])
    errors = []
    for _ in range(epochs):
        for a, t in zip(x, y):
            net = w @ a
            output = 1 if np.any(net >= 0) else -1
            if output != t:
                ids = [int(np.argmax(net))] if t == 1 else np.flatnonzero(net >= 0)
                for i in ids:
                    w[i] += rate * (t - net[i]) * a
        prediction = np.any(x @ w.T >= 0, axis=1).astype(int) * 2 - 1
        errors.append(int(np.count_nonzero(prediction != y)))
        if not errors[-1]:
            break
    return w, prediction, errors


def run():
    from sklearn.datasets import load_digits
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    x = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    y_and = np.array([-1, -1, -1, 1])
    y_xor = np.array([-1, 1, 1, -1])
    w_and, net_and, losses = adaline(x, y_and)
    _, net_xor, _ = adaline(x, y_xor)
    w_xor, pred_xor, errors = madaline(x, y_xor)
    assert np.array_equal(sign(net_and), y_and)
    assert not np.array_equal(sign(net_xor), y_xor)
    assert np.array_equal(pred_xor, y_xor)
    X, y = load_digits(return_X_y=True)
    train, test, yt, yv = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    models = {
        "dummy": DummyClassifier(strategy="prior"),
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)),
        "mlp": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,), random_state=42, early_stopping=True, validation_fraction=0.15, max_iter=250)),
    }
    metrics = {}
    for name, model in models.items():
        model.fit(train, yt)
        prediction = model.predict(test)
        metrics[name] = {
            "accuracy_pct": 100 * accuracy_score(yv, prediction),
            "macro_f1_pct": 100 * f1_score(yv, prediction, average="macro"),
            "correct": int(np.sum(prediction == yv)),
            "test_count": len(yv),
            "confusion_matrix": confusion_matrix(yv, prediction).tolist(),
        }
    return {
        "truth_table": {"inputs": x.tolist(), "and_targets": y_and.tolist(), "xor_targets": y_xor.tolist(), "adaline_and_predictions": sign(net_and).tolist(), "adaline_xor_predictions": sign(net_xor).tolist(), "madaline_xor_predictions": pred_xor.tolist()},
        "adaline_weights_on_and": w_and.tolist(), "adaline_and_mse_per_epoch": losses,
        "madaline_weights_on_xor": w_xor.tolist(), "madaline_xor_errors_per_epoch": errors,
        "digits": {"train_count": len(yt), "test_count": len(yv), "seed": 42, "metrics": metrics},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("neural-results.json"))
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(run(), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
