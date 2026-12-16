import json
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


def metrics(y, p):
    mse = float(mean_squared_error(y, p))
    return dict(mse=mse, rmse=mse**.5, mae=float(mean_absolute_error(y, p)), r2=float(r2_score(y, p)))


def run():
    x, y = load_diabetes(return_X_y=True, scaled=False)
    tr, te = train_test_split(np.arange(len(y)), test_size=.2, random_state=42)
    assert len(tr) == 353 and len(te) == 89 and not set(tr).intersection(te)
    bmi = x[:, [2]]
    cv = KFold(5, shuffle=True, random_state=42)
    candidates = {d: make_pipeline(StandardScaler(), PolynomialFeatures(d, include_bias=False),
                                   LinearRegression()) for d in (1, 2, 3, 5, 9, 15)}
    curve = []
    for d, model in candidates.items():
        s = cross_validate(model, bmi[tr], y[tr], cv=cv, scoring="neg_root_mean_squared_error",
                           return_train_score=True, error_score="raise")
        val = -s["test_score"]
        curve.append(dict(degree=d, train_rmse=float(-s["train_score"].mean()),
                          validation_rmse=float(val.mean()), validation_sd=float(val.std()),
                          fold_rmse=val.tolist()))
    choice = min(curve, key=lambda row: (row["validation_rmse"], row["degree"]))["degree"]
    models = [("mean", DummyRegressor(), bmi), ("linear_bmi", LinearRegression(), bmi),
              ("linear_all", LinearRegression(), x), ("polynomial_selected", candidates[choice], bmi)]
    results, predictions = {}, {"row_ids": te.tolist(), "actual": y[te].tolist()}
    for name, model, features in models:
        model.fit(features[tr], y[tr])
        p = model.predict(features[te])
        predictions[name] = p.tolist()
        results[name] = dict(train=metrics(y[tr], model.predict(features[tr])), test=metrics(y[te], p))
    base = results["linear_bmi"]["test"]
    assert abs(base["rmse"] - 63.7325) < .01
    for row in results.values():
        row["relative_error_reduction_vs_bmi_percent"] = {
            k: 100 * (base[k] - row["test"][k]) / base[k] for k in ("rmse", "mse", "mae")
        }
        row["r2_change_vs_bmi_percentage_points"] = 100 * (row["test"]["r2"] - base["r2"])
    return dict(train_n=len(tr), test_n=len(te), selected_degree=choice, cv=curve,
                models=results, predictions=predictions)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
