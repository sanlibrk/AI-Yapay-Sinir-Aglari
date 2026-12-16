"""Select real Digits test samples after replaying the published experiment."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / "sinir_aglari" / "neural-results.json"


def generate():
    digits = load_digits()
    x, y = digits.data, digits.target
    tr, te = train_test_split(np.arange(len(y)), test_size=0.25, random_state=42, stratify=y)
    models = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)),
        "mlp": make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(64,), random_state=42, early_stopping=True,
            validation_fraction=0.15, max_iter=250
        )),
    }
    predictions = {}
    correct = {}
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))["digits"]
    with threadpool_limits(limits=1):
        for name, model in models.items():
            p = model.fit(x[tr], y[tr]).predict(x[te])
            predictions[name] = p
            correct[name] = p == y[te]
            observed = confusion_matrix(y[te], p).tolist()
            if observed != reference["metrics"][name]["confusion_matrix"]:
                raise ValueError(f"{name}: confusion matrix differs from archived run")
    a, b = correct["logistic"], correct["mlp"]
    cases = {
        "both_correct": a & b,
        "only_logistic_correct": a & ~b,
        "only_mlp_correct": ~a & b,
        "both_wrong": ~a & ~b,
    }
    examples = {}
    for name, mask in cases.items():
        positions = sorted(np.flatnonzero(mask), key=lambda i: te[i])
        examples[name] = [
            {
                "dataset_index_zero_based": int(te[i]),
                "true": int(y[te[i]]),
                "logistic": int(predictions["logistic"][i]),
                "mlp": int(predictions["mlp"][i]),
                "pixels_8x8": digits.images[te[i]].astype(int).tolist(),
            }
            for i in positions[:2]
        ]
    return {
        "dataset": "sklearn.datasets.load_digits",
        "split_seed": 42, "n_train": len(tr), "n_test": len(te),
        "pixel_min": 0, "pixel_max": 16,
        "selection": "Illustrative only: first two examples in each outcome by original zero-based dataset index; not representative across classes.",
        "counts": {name: int(np.count_nonzero(mask)) for name, mask in cases.items()},
        "examples": examples,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "veri_kaniti.json")
    args = parser.parse_args()
    args.output.write_text(json.dumps(generate(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
