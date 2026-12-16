#!/usr/bin/env python3
"""Naive Bayes and random-forest comparison on two labelled teaching datasets."""

import argparse
from types import SimpleNamespace
import csv
from html import escape
import json
from pathlib import Path

import numpy as np
import sklearn
from sklearn.datasets import load_iris
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

SEED = 42
MODELS = ("Çoğunluk", "Gaussian NB", "Karar ağacı", "Random Forest")
PENGUIN_FEATURES = ("bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g")


def load_penguins():
    """Load the vendored Palmer Penguins data; keep only complete measurements."""
    path = Path(__file__).with_name("data") / "penguins.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream)
                if all(row[key] not in ("", "NA") for key in PENGUIN_FEATURES)]
    names = sorted({row["species"] for row in rows})
    return SimpleNamespace(
        data=np.array([[float(row[key]) for key in PENGUIN_FEATURES] for row in rows]),
        target=np.array([names.index(row["species"]) for row in rows]),
        feature_names=PENGUIN_FEATURES,
        target_names=names,
    )


DATASETS = {"iris": load_iris, "penguen": load_penguins}


def models():
    return (DummyClassifier(strategy="most_frequent"),
            GaussianNB(),
            DecisionTreeClassifier(criterion="gini", random_state=SEED),
            RandomForestClassifier(n_estimators=100, criterion="gini", max_features="sqrt",
                                   bootstrap=True, oob_score=True, random_state=SEED,
                                   n_jobs=1))


def analyse():
    result = {"sklearn": sklearn.__version__, "seed": SEED, "scores": [], "predictions": [],
              "confusion": {}, "fold_scores": [], "splits": {},
              "bayes": {"p_jar_a": .5, "p_blue_given_a": 3/7, "p_blue_given_b": 5/7,
                        "p_blue": 4/7, "p_a_given_blue": 3/8, "p_b_given_blue": 5/8}}
    for ds, loader in DATASETS.items():
        data = loader()
        train, test = train_test_split(np.arange(len(data.target)), test_size=.25,
                                       stratify=data.target, random_state=SEED)
        Xtr, Xte, ytr, yte = data.data[train], data.data[test], data.target[train], data.target[test]
        cv = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=3,
                                         random_state=SEED).split(Xtr, ytr))
        result["splits"][ds] = {"train": train.tolist(), "test": test.tolist(),
                                "features": list(data.feature_names),
                                "classes": list(data.target_names),
                                "cv": [{"train": train[a].tolist(), "validation": train[b].tolist()}
                                       for a, b in cv]}
        for name, estimator in zip(MODELS, models()):
            fold = cross_validate(estimator, Xtr, ytr, cv=cv, error_score="raise",
                                  scoring={"accuracy": "accuracy", "macro_f1": "f1_macro"})
            result["fold_scores"].extend(
                dict(dataset=ds, model=name, repetition=i//5+1, fold=i%5+1,
                     accuracy_pct=float(100*a), macro_f1_pct=float(100*f))
                for i, (a, f) in enumerate(zip(fold["test_accuracy"], fold["test_macro_f1"])))
            estimator.fit(Xtr, ytr)
            yhat = estimator.predict(Xte)
            if name == MODELS[0]:
                base = accuracy_score(yte, yhat)
            acc = accuracy_score(yte, yhat)
            result["scores"].append(dict(
                dataset=ds, model=name, train_n=len(train), test_n=len(test),
                train_accuracy_pct=100*accuracy_score(ytr, estimator.predict(Xtr)),
                accuracy_pct=100*acc, correct=int(np.sum(yte == yhat)),
                balanced_accuracy_pct=100*balanced_accuracy_score(yte, yhat),
                macro_f1_pct=100*f1_score(yte, yhat, average="macro", zero_division=0),
                macro_precision_pct=100*precision_score(yte, yhat, average="macro", zero_division=0),
                macro_recall_pct=100*recall_score(yte, yhat, average="macro", zero_division=0),
                accuracy_vs_dummy_pp=100*(acc-base),
                relative_error_reduction_pct=100*(acc-base)/(1-base),
                cv_accuracy_mean_pct=float(100*np.mean(fold["test_accuracy"])),
                cv_accuracy_sd_pp=float(100*np.std(fold["test_accuracy"], ddof=1)),
                cv_macro_f1_mean_pct=float(100*np.mean(fold["test_macro_f1"])),
                oob_accuracy_pct=100*estimator.oob_score_ if name == MODELS[-1] else None))
            result["confusion"][f"{ds} / {name}"] = confusion_matrix(
                yte, yhat, labels=range(len(data.target_names))).tolist()
            result["predictions"].extend(dict(dataset=ds, model=name, row=int(i),
                    true=str(data.target_names[a]), predicted=str(data.target_names[b]))
                    for i, a, b in zip(test, yte, yhat))
    return result


def render_svg(score_rows):
    """Render the measured values, not hand-copied chart data."""
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 490" role="img">',
             '<title>Iris ve Palmer Penguins sınıflandırma deneyleri: test doğruluğu ve makro F1</title>',
             '<rect width="920" height="490" rx="24" fill="#102331"/>',
             '<g font-family="sans-serif" fill="#f0f7f8">',
             '<text x="38" y="55" font-size="31" font-weight="700">Dört model, iki veri seti</text>',
             '<text x="40" y="83" font-size="15" fill="#abd1d6">Ayrılmış test kümesi · doğruluk ve makro F1 (%)</text>']
    for j, ds in enumerate(DATASETS):
        x = 40+j*450
        parts.append(f'<text x="{x}" y="134" font-size="22" font-weight="700">{ds.title()}</text>')
        for i, row in enumerate(r for r in score_rows if r["dataset"] == ds):
            y = 170+i*69
            parts.append(f'<text x="{x}" y="{y}" font-size="16">{escape(row["model"])}</text>')
            for k, (key, colour) in enumerate((("accuracy_pct", "#52dfc1"),
                                                ("macro_f1_pct", "#f6b063"))):
                v = row[key]
                by = y+7+18*k
                parts.append(f'<rect x="{x}" y="{by}" width="{v*2.6:.2f}" height="10" rx="4" fill="{colour}"/>')
                parts.append(f'<text x="{x+269}" y="{by+10}" font-size="12">{v:.1f}%</text>')
    parts.append('<text x="40" y="465" font-size="14" fill="#52dfc1">● Doğruluk</text>')
    parts.append('<text x="163" y="465" font-size="14" fill="#f6b063">● Makro F1</text></g></svg>')
    return "\n".join(parts)


def save(result, out):
    out.mkdir(parents=True, exist_ok=True)
    for key in ("scores", "predictions", "fold_scores"):
        rows = result[key]
        with (out / f"{key}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (out / "results.json").write_text(json.dumps(
        {k:v for k,v in result.items() if k not in {"predictions", "fold_scores"}},
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "classification.svg").write_text(render_svg(result["scores"]), encoding="utf-8")


def validate(result):
    for ds, data in result["splits"].items():
        train, test = set(data["train"]), set(data["test"])
        assert train.isdisjoint(test) and len(train | test) == len(DATASETS[ds]().target)
        assert len(data["cv"]) == 15
        for split in data["cv"]:
            a, b = set(split["train"]), set(split["validation"])
            assert a.isdisjoint(b) and (a | b) == train
        for row in (r for r in result["scores"] if r["dataset"] == ds):
            matrix = np.array(result["confusion"][f'{ds} / {row["model"]}'])
            assert matrix.sum() == len(test) and matrix.trace() == row["correct"]
            assert np.isclose(row["accuracy_pct"], row["correct"] / len(test)*100)
    assert np.isclose(.5*3/7 / result["bayes"]["p_blue"], result["bayes"]["p_a_given_blue"])
    assert np.isclose(result["bayes"]["p_a_given_blue"] + result["bayes"]["p_b_given_blue"], 1)
    assert len(result["scores"]) == 8 and len(result["fold_scores"]) == 120
    assert render_svg(result["scores"]).startswith("<svg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=Path(__file__).parent / "results", type=Path)
    parser.add_argument("--check-only", action="store_true", help="verify without writing files")
    args = parser.parse_args()
    result = analyse()
    validate(result)
    for row in result["scores"]:
        print(f'{row["dataset"]:4} {row["model"]:13} test={row["accuracy_pct"]:6.2f}% '
              f'F1={row["macro_f1_pct"]:6.2f}% CV={row["cv_accuracy_mean_pct"]:6.2f}% '
              f'({row["correct"]}/{row["test_n"]})')
    if not args.check_only:
        save(result, args.out)
