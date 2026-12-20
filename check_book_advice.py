"""Check two key pieces of advice from the books on data, reproducibly.

Experiment 1 (ISL, ch. 5; MML, sec. 8.2.4): one random train/validation
split gives an unstable error estimate; K-fold cross-validation is more
reliable. Data: Auto from the ISLP_labs repository.

Experiment 2 (ESL, sec. 7.10.2 "the wrong way to do cross-validation";
Géron, ch. 2 on pipelines): selecting features on ALL data before
cross-validation leaks information and inflates quality. Data: pure noise,
so the honest accuracy is 50%.

Run: .venv/bin/python check_book_advice.py
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

SEED = 0
AUTO_CSV = Path("/home/user/intro-stat-learning/islp_labs/Auto.csv")


def load_auto(path: Path) -> pd.DataFrame:
    """Load Auto and drop rows with unknown horsepower ('?'), as ISL does."""
    df = pd.read_csv(path, na_values="?").dropna(subset=["horsepower"])
    assert len(df) == 392, f"expected 392 rows as in ISL, got {len(df)}"
    return df


def poly_model(degree: int):
    """Polynomial regression mpg ~ horsepower of the given degree."""
    return make_pipeline(PolynomialFeatures(degree, include_bias=False), LinearRegression())


def experiment_split_vs_cv(df: pd.DataFrame, n_splits: int = 100) -> pd.DataFrame:
    """Compare the spread of single-split MSE with 10-fold CV MSE per degree."""
    X, y = df[["horsepower"]].to_numpy(), df["mpg"].to_numpy()
    rows = []
    for degree in (1, 2, 3):
        single = []
        for seed in range(n_splits):
            X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=196, random_state=seed)
            model = poly_model(degree).fit(X_tr, y_tr)
            single.append(mean_squared_error(y_va, model.predict(X_va)))
        cv_runs = []
        for seed in range(20):  # repeat CV with different shuffles to see its own spread
            kf = KFold(10, shuffle=True, random_state=seed)
            cv_runs.append(-cross_val_score(poly_model(degree), X, y, cv=kf,
                                            scoring="neg_mean_squared_error").mean())
        rows.append({
            "степень": degree,
            "1 разбивка: мин MSE": min(single),
            "1 разбивка: макс MSE": max(single),
            "1 разбивка: разброс (std)": np.std(single),
            "10-fold CV: среднее MSE": np.mean(cv_runs),
            "10-fold CV: разброс (std)": np.std(cv_runs),
        })
    return pd.DataFrame(rows).round(2)


def experiment_leakage(n: int = 50, p: int = 5000, k: int = 100) -> dict:
    """Wrong vs right way to combine feature selection with cross-validation."""
    rng = np.random.default_rng(SEED)
    X = rng.normal(size=(n, p))
    y = rng.integers(0, 2, size=n)  # labels unrelated to X: true accuracy = 0.5
    cv = KFold(5, shuffle=True, random_state=SEED)

    # Wrong: choose the k "best" features using all labels, then cross-validate.
    X_sel = SelectKBest(f_classif, k=k).fit_transform(X, y)
    wrong = cross_val_score(LogisticRegression(max_iter=1000), X_sel, y, cv=cv)

    # Right: selection is inside the pipeline, refit on each training fold only.
    pipe = make_pipeline(SelectKBest(f_classif, k=k), LogisticRegression(max_iter=1000))
    right = cross_val_score(pipe, X, y, cv=cv)
    return {"неправильно (отбор до CV)": wrong, "правильно (отбор в Pipeline)": right}


def main() -> None:
    """Run both experiments and print the results."""
    df = load_auto(AUTO_CSV)
    log.info("Эксперимент 1. MSE для mpg ~ полином(horsepower), Auto, n=%d", len(df))
    log.info("%s\n", experiment_split_vs_cv(df).to_string(index=False))

    log.info("Эксперимент 2. Шум: n=50, признаков=5000, честная точность = 0.50")
    for name, scores in experiment_leakage().items():
        log.info("  %-30s accuracy = %.2f ± %.2f (по 5 фолдам)", name, scores.mean(), scores.std())


if __name__ == "__main__":
    main()
