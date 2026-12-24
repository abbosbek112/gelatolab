"""Train every model on the real dataset and export all numbers used by the web app.

    .venv/Scripts/python ml/train_and_export.py
Outputs: web/data/results.json (metrics, charts) and web/data/models.json (inference).
"""
import itertools
import json
import platform
import re
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, mean_absolute_error,
                             mean_squared_error, precision_recall_fscore_support, r2_score)
from sklearn.model_selection import (GridSearchCV, KFold, StratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from preprocessing import (FEATURES, RAIN_MAP, SEED, TARGET, OutlierRule, fix_mixed_types,
                           leakage_free_folds, load_raw, parse_rain)

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "Ice-cream-sales-dataset.csv"
OUT = ROOT / "web" / "data"
CLASS_NAMES = ["Past", "O‘rta", "Yuqori"]
INJECTED_LIMIT = 4000  # reporting only: the data has an empty gap from 2500 to 8000


def rnd(x, n=6):
    """Recursively convert numpy types and round floats for JSON."""
    if isinstance(x, dict):
        return {str(k): rnd(v, n) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [rnd(v, n) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if np.isnan(x) else round(float(x), n)
    return x


def reg_metrics(y, pred):
    mse = mean_squared_error(y, pred)
    return {"n": len(y), "mae": mean_absolute_error(y, pred), "mse": mse,
            "rmse": float(np.sqrt(mse)), "r2": r2_score(y, pred)}


# ---------------------------------------------------------------- 1. audit
def audit(raw, parsed):
    unique = raw.drop_duplicates()
    columns = {}
    for name in raw.columns:
        s = raw[name]
        info = {"dtype": str(s.dtype), "missing": int(s.isna().sum()),
                "missing_pct": 100 * s.isna().mean(), "unique": int(s.nunique())}
        if pd.api.types.is_numeric_dtype(s):
            q1, med, q3 = s.quantile([0.25, 0.5, 0.75])
            low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
            info |= {"min": s.min(), "q1": q1, "median": med, "q3": q3, "max": s.max(),
                     "mean": s.mean(), "std": s.std(), "iqr_low": low, "iqr_high": high,
                     "iqr_outliers": int(((s < low) | (s > high)).sum())}
        columns[name] = info

    rain = raw["Rainfall_Intensity"]
    is_mm = rain.str.endswith("mm")
    sales = unique[TARGET].dropna()
    edges = [0, 500, 1000, 1500, 2000, 2500, 4000, 8000, 12000, 20000]
    return {
        "rows": len(raw), "cols": list(raw.columns), "columns": columns,
        "duplicates": int(raw.duplicated().sum()), "duplicate_pct": 100 * raw.duplicated().mean(),
        "rain_categories": rain[~is_mm].value_counts().to_dict(),
        "rain_mm_count": int(is_mm.sum()),
        "rain_examples": [{"raw": v, "parsed": parse_rain(v)}
                          for v in ["None", "Light", "Moderate", "Heavy", "Extreme",
                                    *rain[is_mm].head(4)]],
        "rain_map": RAIN_MAP,
        "pandas_none_trap": int(pd.read_csv(CSV)["Rainfall_Intensity"].isna().sum()),
        "sales_hist": [{"from": a, "to": b, "count": int(((sales >= a) & (sales < b)).sum())}
                       for a, b in zip(edges, edges[1:])],
        "u_shape": u_shape(parsed.drop_duplicates()),
    }


def u_shape(df):
    d = df[df.Temperature.between(-5, 45) & (df[TARGET] < INJECTED_LIMIT)]
    bins = np.floor(d.Temperature / 5) * 5
    table = d.groupby([bins, d.Is_Weekend])[TARGET].agg(["median", "size"])
    out = []
    for start in sorted(bins.unique()):
        row = {"from": start, "to": start + 5}
        for flag, key in ((0, "weekday"), (1, "weekend")):
            if (start, flag) in table.index:
                row[key] = table.loc[(start, flag), "median"]
                row[f"{key}_n"] = int(table.loc[(start, flag), "size"])
        out.append(row)
    return out


# ---------------------------------------------------------------- 2. simple line lab
def fit_line(df):
    d = df.dropna(subset=["Temperature", TARGET])
    model = LinearRegression().fit(d[["Temperature"]], d[TARGET])
    return model, d, {"w": model.coef_[0], "b": model.intercept_,
                      **reg_metrics(d[TARGET], model.predict(d[["Temperature"]]))}


def pack_points(d):
    return [[round(t, 4), round(s, 4)] for t, s in zip(d.Temperature, d[TARGET])]


def line_lab(train_with_dups, train_clean, rule):
    out = {}
    for key, frame in (("raw", train_with_dups), ("clean", train_clean)):
        _, d, stats = fit_line(frame)
        out[key] = {"fit": stats, "points": pack_points(d)}

    # Why not a single global IQR fence? Compare removal strategies on the train split.
    base = train_with_dups.drop_duplicates()
    q1, q3 = base[TARGET].quantile([0.25, 0.75])
    t1, t3 = base.Temperature.quantile([0.25, 0.75])
    blind = base[(base[TARGET].between(q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)))
                 & (base.Temperature.isna()
                    | base.Temperature.between(t1 - 1.5 * (t3 - t1), t3 + 1.5 * (t3 - t1)))]
    strategies = []
    for key, label, frame in (("none", "Tozalanmagan", base),
                              ("blind", "Global 1.5×IQR", blind),
                              ("binned", "Harorat oralig‘ida 3×IQR", rule.clean(base))):
        removed = base.loc[base.index.difference(frame.index)]
        strategies.append({
            "key": key, "label": label, "removed": len(removed),
            "removed_injected": int((removed[TARGET] > INJECTED_LIMIT).sum()),
            "removed_natural_cold": int(((removed[TARGET] <= INJECTED_LIMIT)
                                         & removed.Temperature.between(OutlierRule.T_VALID[0], 5, inclusive="left")).sum()),
            "fit": fit_line(frame)[2]})
    out["strategies"] = strategies
    return out


# ---------------------------------------------------------------- 3. data doctor
def data_doctor(train_raw, test_clean, rule):
    """16 states of four fixes. train_raw keeps duplicates; the test set never changes."""
    states = {}
    for flags in itertools.product([0, 1], repeat=4):
        mixed, dedup, impute, outliers = flags
        frame = train_raw.dropna(subset=[TARGET])
        if dedup:
            frame = frame.drop_duplicates()
        if outliers:
            frame = rule.clean(frame)
        # Without the mixed-type fix the rain column is text and cannot enter the model.
        features = FEATURES if mixed else FEATURES[:3]
        if impute:
            fit_frame = frame
            imputer = SimpleImputer(strategy="median").fit(fit_frame[features])
        else:  # listwise deletion
            fit_frame = frame.dropna(subset=features)
            imputer = SimpleImputer(strategy="median").fit(fit_frame[features])
        X = imputer.transform(fit_frame[features])
        model = LinearRegression().fit(X, fit_frame[TARGET])
        X_test = imputer.transform(test_clean[features])
        line_frame = frame if not impute else frame.assign(
            Temperature=frame.Temperature.fillna(frame.Temperature.median()))
        line_model, _, line = fit_line(line_frame)
        test_line = test_clean.dropna(subset=["Temperature"])
        states["".join(map(str, flags))] = {
            "rows": len(fit_frame),
            "line": line,
            "line_test": reg_metrics(test_line[TARGET],
                                     line_model.predict(test_line[["Temperature"]])),
            "multi": {"features": features, "coef": dict(zip(features, model.coef_)),
                      "intercept": model.intercept_,
                      "own": reg_metrics(fit_frame[TARGET], model.predict(X)),
                      "test": reg_metrics(test_clean[TARGET], model.predict(X_test))},
        }

    # A fixed visual sample: every anomaly plus a random slice of normal rows.
    frame = train_raw.dropna(subset=[TARGET])
    kind = pd.Series("ok", index=frame.index)
    kind[frame.Rainfall_Intensity.str.endswith("mm")] = "mm"
    kind[frame[FEATURES[:2]].isna().any(axis=1)] = "missing"
    kind[~rule.mask(frame)] = "outlier"
    kind[frame.duplicated()] = "dup"
    special = [kind[kind == k].sample(min(n, (kind == k).sum()), random_state=SEED)
               for k, n in (("outlier", 80), ("dup", 80), ("missing", 160), ("mm", 220))]
    normal = kind[kind == "ok"].sample(1100, random_state=SEED)
    chosen = pd.concat([normal, *special])
    median_t = train_raw.Temperature.median()
    points = [{"t": None if np.isnan(r.Temperature) else round(r.Temperature, 2),
               "s": round(r.Sales_Revenue, 1), "k": chosen[i],
               "rain": r.Rainfall_Intensity}
              for i, r in frame.loc[chosen.index].iterrows()]
    return {"states": states, "points": points, "median_t": median_t}


# ---------------------------------------------------------------- 4. regression arena
# [snippet:feature_engineering]
def engineer(X):
    """Columns: T, H, Weekend, Rain, T^2, T^3, T*Rain."""
    t, rain = X[:, 0], X[:, 3]
    return np.column_stack([X, t ** 2, t ** 3, t * rain])


ENGINEERED_POWERS = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1],
                     [2, 0, 0, 0], [3, 0, 0, 0], [1, 0, 0, 1]]
# [/snippet]


# [snippet:polynomial]
def poly_pipeline(degree=1):
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),   # fitted inside each fold
        ("expand", PolynomialFeatures(degree=degree, include_bias=False)),
        ("scale", StandardScaler()),                     # numerical stability for T^4
        ("model", LinearRegression()),
    ])


def engineered_pipeline():
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("expand", FunctionTransformer(engineer)),
        ("scale", StandardScaler()),
        ("model", LinearRegression()),
    ])
# [/snippet]


def export_linear(pipe):
    """Rewrite a fitted pipeline as intercept + sum(coef * product(feature ** power))."""
    scale, model, expand = pipe["scale"], pipe["model"], pipe["expand"]
    powers = (expand.powers_.tolist() if hasattr(expand, "powers_") else ENGINEERED_POWERS)
    coef = model.coef_ / scale.scale_
    intercept = model.intercept_ - np.sum(model.coef_ * scale.mean_ / scale.scale_)
    return {"medians": pipe["impute"].statistics_.tolist(), "powers": powers,
            "coef": coef.tolist(), "intercept": float(intercept)}


# [snippet:regression_cv]
REG_SCORING = {"mae": "neg_mean_absolute_error", "mse": "neg_mean_squared_error",
               "rmse": "neg_root_mean_squared_error", "r2": "r2"}


def summarize_cv(scores, names):
    out = {}
    for name in names:
        sign = 1 if name in ("r2", "accuracy", "precision", "recall", "f1") else -1
        values = sign * scores[f"test_{name}"]
        out[name] = {"mean": values.mean(), "std": values.std(), "folds": values.tolist()}
    return out


def degree_search(X, y, folds):
    search = GridSearchCV(poly_pipeline(), {"expand__degree": [1, 2, 3, 4]}, cv=folds,
                          scoring=REG_SCORING, refit=False, return_train_score=True)
    search.fit(X, y)
    return search.cv_results_
# [/snippet]


def fe_ablation(X, y, folds):
    """CV RMSE after adding one more handcrafted term to the Feature Engineering model."""
    extras = {"—": None, "Humidity×Temp": lambda a: a[:, 1] * a[:, 0], "Rain²": lambda a: a[:, 3] ** 2,
              "Humidity×Rain": lambda a: a[:, 1] * a[:, 3], "Weekend×Temp": lambda a: a[:, 2] * a[:, 0]}
    rows = []
    for name, extra in extras.items():
        def build(a, extra=extra):
            return engineer(a) if extra is None else np.column_stack([engineer(a), extra(a)])
        pipe = engineered_pipeline().set_params(expand=FunctionTransformer(build))
        scores = cross_validate(pipe, X, y, cv=folds, scoring="neg_root_mean_squared_error")
        rows.append({"added": name, "cv_rmse": -scores["test_score"].mean()})
    return rows


def fold_lens(train, folds, specs):
    """5-fold prediction curves over temperature (-5..41 C) for clean vs raw (meteorite) folds."""
    temps = np.arange(-5, 42, 1, dtype=float)
    probe = pd.DataFrame({
        "Temperature": temps,
        "Humidity": np.full(len(temps), 65.0),
        "Is_Weekend": np.zeros(len(temps)),
        "Rain_mm": np.zeros(len(temps)),
    })
    raw_folds = list(KFold(5, shuffle=True, random_state=SEED).split(train))
    curves = {}
    for key, _, pipe in specs:
        entry = {}
        for mode, idx_folds in (("clean", folds), ("raw", raw_folds)):
            fold_preds = []
            for tr_idx, _ in idx_folds:
                fitted = clone(pipe).fit(train.iloc[tr_idx][FEATURES], train.iloc[tr_idx][TARGET])
                fold_preds.append([round(float(v), 1) for v in fitted.predict(probe)])
            entry[mode] = fold_preds
        curves[key] = entry
    return {"temps": temps.tolist(), "humidity": 65, "models": curves}


def regression_arena(train, train_clean, test_dedup, test_clean, folds):
    X, y = train[FEATURES], train[TARGET]
    res = degree_search(X, y, folds)
    grid = [{"degree": int(p["expand__degree"]),
             "train_rmse": -res["mean_train_rmse"][i],
             "cv_rmse": -res["mean_test_rmse"][i], "cv_rmse_std": res["std_test_rmse"][i],
             "cv_mae": -res["mean_test_mae"][i], "cv_mse": -res["mean_test_mse"][i],
             "cv_r2": res["mean_test_r2"][i]}
            for i, p in enumerate(res["params"])]
    best_degree = min(grid, key=lambda g: g["cv_rmse"])["degree"]

    specs = [("linear", "Linear", poly_pipeline(1)),
             ("poly2", "Polynomial 2", poly_pipeline(2)),
             ("poly3", "Polynomial 3", poly_pipeline(3)),
             ("fe", "Feature Engineering", engineered_pipeline()),
             ("poly4", "Polynomial 4", poly_pipeline(4))]
    sample = test_clean.sample(700, random_state=SEED)
    models, params = [], {}
    for key, label, pipe in specs:
        cv = cross_validate(pipe, X, y, cv=folds, scoring=REG_SCORING, return_train_score=True)
        pipe.fit(train_clean[FEATURES], train_clean[TARGET])
        resid = test_clean[TARGET].to_numpy() - pipe.predict(test_clean[FEATURES])
        sample_pred = pipe.predict(sample[FEATURES])
        hist, edges = np.histogram(resid, bins=31, range=(-620, 620))
        bins = np.floor(test_clean.Temperature / 5) * 5
        by_temp = pd.DataFrame({"bin": bins, "r": resid}).groupby("bin").r.agg(["mean", "size"])
        params[key] = export_linear(pipe)
        models.append({
            "key": key, "label": label, "terms": len(params[key]["coef"]),
            "cv": summarize_cv(cv, REG_SCORING),
            "cv_train_rmse": -cv["train_rmse"].mean(),
            "train": reg_metrics(train_clean[TARGET], pipe.predict(train_clean[FEATURES])),
            "test": reg_metrics(test_clean[TARGET], pipe.predict(test_clean[FEATURES])),
            "test_with_outliers": reg_metrics(test_dedup[TARGET],
                                              pipe.predict(test_dedup[FEATURES])),
            "residuals": [[round(p, 1), round(float(a - p), 1)]
                          for p, a in zip(sample_pred, sample[TARGET])],
            "residual_hist": {"edges": edges, "counts": hist},
            "residual_by_temp": [{"from": i, "mean": r["mean"], "n": int(r["size"])}
                                 for i, r in by_temp.iterrows() if r["size"] >= 10],
        })
    points = [[None if np.isnan(v) else round(float(v), 2) for v in row]
              for row in sample[[*FEATURES, TARGET]].to_numpy()]
    return {"grid": grid, "best_degree": best_degree, "models": models, "points": points,
            "fe_ablation": fe_ablation(X, y, folds),
            "fold_lens": fold_lens(train, folds, specs)}, params


# ---------------------------------------------------------------- 5. classification arena
# [snippet:classification]
CLF_SCORING = {"accuracy": "accuracy", "precision": "precision_macro",
               "recall": "recall_macro", "f1": "f1_macro"}


def classifier_specs():
    impute = ("impute", SimpleImputer(strategy="median"))
    return [
        ("tree", "Decision Tree",
         Pipeline([impute, ("model", DecisionTreeClassifier(random_state=SEED))]),
         {"model__max_depth": [3, 4, 5, 6, 8, 10, 12, None],
          "model__min_samples_leaf": [1, 10, 25, 50]}),
        ("knn", "KNN",
         Pipeline([impute, ("scale", StandardScaler()),      # distances need equal scales
                   ("model", KNeighborsClassifier(algorithm="brute"))]),
         {"model__n_neighbors": [3, 5, 9, 15, 21, 31, 41, 51, 71],
          "model__weights": ["uniform", "distance"]}),
        ("forest", "Random Forest",
         Pipeline([impute, ("model", RandomForestClassifier(random_state=SEED))]),
         {"model__n_estimators": [50, 100, 200], "model__max_depth": [6, 8, 10],
          "model__min_samples_leaf": [5, 20]}),
    ]


def to_classes(sales, thresholds):
    return np.searchsorted(thresholds, sales, side="left")  # <= q33 -> 0, <= q67 -> 1
# [/snippet]


def clf_metrics(y, pred):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, pred, average="macro", zero_division=0)
    per = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    return {"accuracy": accuracy_score(y, pred), "precision": precision, "recall": recall,
            "f1": f1, "confusion": confusion_matrix(y, pred, labels=[0, 1, 2]),
            "per_class": [{"precision": per[0][i], "recall": per[1][i], "f1": per[2][i],
                           "support": int(per[3][i])} for i in range(3)]}


def export_tree(tree):
    t = tree.tree_
    value = t.value[:, 0, :]
    proba = value / value.sum(axis=1, keepdims=True)
    leaf = t.children_left == -1
    return {"f": t.feature.tolist(), "th": [0 if l else float(v) for v, l in zip(t.threshold, leaf)],
            "l": t.children_left.tolist(), "r": t.children_right.tolist(),
            "p": [[round(float(v), 7) for v in p] if l else 0 for p, l in zip(proba, leaf)]}


def export_classifier(key, pipe):
    model = pipe["model"]
    base = {"medians": pipe["impute"].statistics_.tolist()}
    if key == "tree":
        return base | {"trees": [export_tree(model)]}
    if key == "forest":
        return base | {"trees": [export_tree(e) for e in model.estimators_]}
    train = model._fit_X
    return base | {"mean": pipe["scale"].mean_.tolist(), "scale": pipe["scale"].scale_.tolist(),
                   "k": model.n_neighbors, "weights": model.weights,
                   "X": np.round(train, 5).ravel().tolist(), "y": model._y.tolist()}


def classification_arena(train, train_clean, test_clean):
    thresholds = train_clean[TARGET].quantile([1 / 3, 2 / 3]).to_numpy()
    X = train[FEATURES]
    y = to_classes(train[TARGET].to_numpy(), thresholds)
    folds = leakage_free_folds(train, StratifiedKFold(5, shuffle=True, random_state=SEED), y)
    y_fit = to_classes(train_clean[TARGET].to_numpy(), thresholds)
    y_test = to_classes(test_clean[TARGET].to_numpy(), thresholds)

    models, exports, fitted = [], {}, {}
    for key, label, pipe, grid in classifier_specs():
        # [snippet:classification_search]
        search = GridSearchCV(pipe, grid, cv=folds, scoring=CLF_SCORING, refit=False,
                              return_train_score=True, n_jobs=-1)
        search.fit(X, y)
        res = search.cv_results_
        best = int(np.argmax(res["mean_test_f1"]))          # chosen by CV, never by test
        pipe.set_params(**res["params"][best]).fit(train_clean[FEATURES], y_fit)
        # [/snippet]
        cv = {name: {"mean": res[f"mean_test_{name}"][best], "std": res[f"std_test_{name}"][best],
                     "folds": [res[f"split{i}_test_{name}"][best] for i in range(5)]}
              for name in CLF_SCORING}
        top = np.argsort(-res["mean_test_f1"])[:8]
        entry = {
            "key": key, "label": label, "candidates": len(res["params"]),
            "best_params": {k.split("__")[1]: v for k, v in res["params"][best].items()},
            "cv": cv, "cv_train_f1": res["mean_train_f1"][best],
            "train": clf_metrics(y_fit, pipe.predict(train_clean[FEATURES])),
            "test": clf_metrics(y_test, pipe.predict(test_clean[FEATURES])),
            "leaderboard": [{"params": {k.split("__")[1]: v for k, v in res["params"][i].items()},
                             "f1": res["mean_test_f1"][i], "std": res["std_test_f1"][i],
                             "train_f1": res["mean_train_f1"][i]} for i in top],
            "curve": validation_curve_rows(key, res),
        }
        if hasattr(pipe["model"], "feature_importances_"):
            entry["importances"] = dict(zip(FEATURES, pipe["model"].feature_importances_))
        models.append(entry)
        exports[key] = export_classifier(key, pipe)
        fitted[key] = pipe
        print(f"  {label:14s} cv_f1={cv['f1']['mean']:.4f} test_f1={entry['test']['f1']:.4f} "
              f"{entry['best_params']}")

    dummy = DummyClassifier(strategy="most_frequent").fit(train_clean[FEATURES], y_fit)
    return {
        "thresholds": thresholds, "class_names": CLASS_NAMES,
        "train_counts": np.bincount(y_fit, minlength=3),
        "test_counts": np.bincount(y_test, minlength=3),
        "baseline": clf_metrics(y_test, dummy.predict(test_clean[FEATURES])),
        "models": models,
        "best": max(models, key=lambda m: m["cv"]["f1"]["mean"])["key"],
    }, exports, fitted


def validation_curve_rows(key, res):
    """Best CV score for each value of the headline hyperparameter."""
    name = {"tree": "model__max_depth", "knn": "model__n_neighbors",
            "forest": "model__n_estimators"}[key]
    rows = {}
    for i, params in enumerate(res["params"]):
        value = params[name]
        if value not in rows or res["mean_test_f1"][i] > rows[value]["cv"]:
            rows[value] = {"value": "∞" if value is None else value,
                           "cv": res["mean_test_f1"][i], "train": res["mean_train_f1"][i]}
    return {"param": name.split("__")[1], "rows": list(rows.values())}


# ---------------------------------------------------------------- main
def parity_cases(reg_params, reg_pipes, clf_fitted, test_clean):
    """Inputs plus scikit-learn outputs; ml/parity.mjs checks the browser code against them."""
    rng = np.random.default_rng(SEED)
    random = np.column_stack([rng.uniform(-5, 42, 300), rng.uniform(20, 100, 300),
                              rng.integers(0, 2, 300), rng.uniform(0, 50, 300)])
    random[:10, 0] = np.nan
    random[10:20, 1] = np.nan
    X = pd.DataFrame(np.vstack([random, test_clean[FEATURES].to_numpy()[:300]]), columns=FEATURES)
    return {"inputs": [[None if np.isnan(v) else float(v) for v in row] for row in X.to_numpy()],
            "regression": {k: p.predict(X).tolist() for k, p in reg_pipes.items()},
            "classification": {k: p.predict_proba(X).tolist() for k, p in clf_fitted.items()}}


def snippets():
    found = {}
    for path in sorted((ROOT / "ml").glob("*.py")):
        text = path.read_text(encoding="utf-8")
        for name, body in re.findall(r"^[ \t]*# \[snippet:(\w+)\]\n(.*?)^[ \t]*# \[/snippet\]$",
                                     text, re.S | re.M):
            found[name] = {"file": f"ml/{path.name}", "code": textwrap.dedent(body).rstrip()}
    return found


def main():
    raw = load_raw(CSV)
    parsed = fix_mixed_types(raw)

    # [snippet:split]
    # 1) types  2) duplicates  3) rows without a target  4) split  5) fit everything on train
    deduped = parsed.drop_duplicates(subset=list(raw.columns))
    labelled = deduped.dropna(subset=[TARGET])
    train, test = train_test_split(labelled, test_size=0.2, random_state=SEED)

    rule = OutlierRule().fit(train)                 # fences come from train only
    train_clean, test_clean = rule.clean(train), rule.clean(test)
    folds = leakage_free_folds(train, KFold(5, shuffle=True, random_state=SEED))
    # [/snippet]

    # Data Doctor needs the pre-dedup training pool: every raw copy of a training row.
    keys = list(raw.columns)
    train_keys = pd.MultiIndex.from_frame(train[keys])
    train_with_dups = parsed[pd.MultiIndex.from_frame(parsed[keys]).isin(train_keys)]

    print("audit / lab / data doctor ...")
    results = {
        "meta": {"seed": SEED, "python": platform.python_version(), "pandas": pd.__version__,
                 "numpy": np.__version__, "sklearn": sklearn.__version__,
                 "features": FEATURES, "target": TARGET},
        "audit": audit(raw, parsed),
        "cleaning": {
            "raw": len(raw), "after_dedup": len(deduped), "after_target": len(labelled),
            "train": len(train), "test": len(test),
            "train_clean": len(train_clean), "test_clean": len(test_clean),
            "train_removed_injected": int(((~rule.mask(train)) & (train[TARGET] > INJECTED_LIMIT)).sum()),
            "train_injected": int((train[TARGET] > INJECTED_LIMIT).sum()),
            "train_removed_total": len(train) - len(train_clean),
            "medians": train_clean[FEATURES].median().to_dict(),
            "fences": [{"from": b * rule.width, "to": (b + 1) * rule.width, "low": lo, "high": hi}
                       for b, lo, hi in zip(rule.bins_, rule.low_, rule.high_)],
        },
        "lab": line_lab(train_with_dups, train_clean, rule),
        "doctor": data_doctor(train_with_dups, test_clean, rule),
    }
    print("regression ...")
    results["regression"], reg_params = regression_arena(
        train, train_clean, test, test_clean, folds)
    print("classification ...")
    results["classification"], clf_exports, clf_fitted = classification_arena(
        train, train_clean, test_clean)
    results["code"] = snippets()
    results["ranges"] = {c: [train_clean[c].min(), train_clean[c].max()] for c in FEATURES}

    OUT.mkdir(parents=True, exist_ok=True)

    def dump(name, payload):
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        (OUT / name).write_text(text, encoding="utf-8")
        print(f"wrote {name}: {len(text.encode()) / 1e6:.2f} MB")

    payload = rnd(results)
    # Coefficients keep full precision: rounding them breaks high-degree polynomials.
    payload["regression"]["params"] = reg_params
    dump("results.json", payload)
    dump("models.json", {"classifiers": clf_exports})

    reg_pipes = {}
    for key, pipe in (("linear", poly_pipeline(1)), ("poly2", poly_pipeline(2)),
                      ("poly3", poly_pipeline(3)), ("poly4", poly_pipeline(4)),
                      ("fe", engineered_pipeline())):
        reg_pipes[key] = pipe.fit(train_clean[FEATURES], train_clean[TARGET])
    (ROOT / "ml" / "parity_cases.json").write_text(
        json.dumps(parity_cases(reg_params, reg_pipes, clf_fitted, test_clean)), encoding="utf-8")

    print("\nRegression (5-fold CV / clean test)")
    for m in results["regression"]["models"]:
        print(f"  {m['label']:20s} cv_rmse={m['cv']['rmse']['mean']:8.2f} "
              f"test_mae={m['test']['mae']:7.2f} test_rmse={m['test']['rmse']:7.2f} "
              f"r2={m['test']['r2']:.4f} | with outliers rmse={m['test_with_outliers']['rmse']:.1f}")
    print("GridSearchCV degree:", results["regression"]["best_degree"])


if __name__ == "__main__":
    main()
