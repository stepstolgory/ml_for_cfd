import argparse


import config
import numpy as np
import pandas as pd
import scipy.stats as stats
from ml_plotter import (
    visualise_phaseA_data,
    visualise_phaseB_data,
    visualise_score_distribution,
    plot_permutation_test,
    plot_roc,
)
from plotter import compute_velocity
from scipy.ndimage import uniform_filter
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_curve,
    roc_auc_score,
)
from sklearn.model_selection import (
    GroupKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
    permutation_test_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data import Pair, pairs_from_index


def _round_sig(x: np.ndarray, sig: int = 7) -> np.ndarray:

    x = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(x)
    nz = x != 0

    mag = np.floor(np.log10(np.abs(x[nz])))
    factor = 10 ** (sig - 1 - mag)
    out[nz] = np.round(x[nz] * factor) / factor
    return out


def _median_sig_fig_res(field: np.ndarray, sig: int = 7) -> float:
    rounded = _round_sig(field, sig)
    abs_field = np.abs(field)
    mask = abs_field > 0
    rel = np.abs(field[mask] - rounded[mask]) / abs_field[mask]
    return float(np.median(rel))


def _split_data(df: pd.DataFrame):
    y = df["label"]
    X = df.drop(columns="label")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=config.SEED
    )
    return X_train, X_test, y_train, y_test


def _scale_data(train, test):
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train)
    test_scaled = scaler.transform(test)
    return train_scaled, test_scaled


def _normalise(field: np.ndarray) -> np.ndarray:
    rms = np.sqrt(np.mean(field**2))
    return field / rms


def _setup(phase: int, n_splits: int = 5):
    df = load_data(phase)
    y = df["label"]
    X = df.drop(columns="label")
    model = make_pipeline(StandardScaler(), SVC(kernel="rbf", random_state=config.SEED))
    if phase == 0:
        groups = None
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config.SEED)
    else:
        groups = X.pop("key")
        cv = GroupKFold(n_splits=n_splits)
    return X, y, groups, model, cv


def featurise_A(field: np.ndarray, pair: Pair):
    return {
        "sig_fig_res": _median_sig_fig_res(field),
        "re": pair.re,
        "log2_scale": np.log2(pair.scale),
    }


def featurise_B(field: np.ndarray, pair: Pair):
    f = _normalise(field)

    gy, gx = np.gradient(f)
    lap = (
        np.roll(f, 1, 0)
        + np.roll(f, -1, 0)
        + np.roll(f, 1, 1)
        + np.roll(f, -1, 1)
        - 4 * f
    )
    uy, ux = compute_velocity(f)
    ke = 0.5 * (np.power(ux, 2) + np.power(uy, 2))

    F = np.fft.fft2(f)
    P = np.abs(F) ** 2
    P[0, 0] = 0
    ny, nx = f.shape
    ky = np.fft.fftfreq(ny)[:, None]
    kx = np.fft.fftfreq(nx)[None, :]
    k = np.sqrt(ky**2 + kx**2)
    hf_frac = float(P[k > 0.25].sum() / P.sum())
    rough = float(np.sqrt(np.mean((f - uniform_filter(f, size=3)) ** 2)))

    return {
        "skew": float(stats.skew(f, axis=None)),
        "kurt": float(stats.kurtosis(f, axis=None)),
        "q10": float(np.quantile(f, 0.10)),
        "q90": float(np.quantile(f, 0.90)),
        "grad_rms": float(np.sqrt(np.mean(gx**2 + gy**2))),
        "lap_rms": float(np.sqrt(np.mean(lap[1:-1, 1:-1] ** 2))),
        "mean_ke": float(np.mean(ke)),
        "std_ke": float(np.std(ke)),
        "hf_frac": hf_frac,
        "rough": rough,
        "re": pair.re,
        "log2_scale": np.log2(pair.scale),
        "key": pair.key,
    }


def load_data(phase: int = 0) -> pd.DataFrame:
    rows = []
    pairs = pairs_from_index()
    for p in pairs:
        # if p.both_converged:
        sp, dp, _res = p.load()
        if phase == 0:
            rows.append(featurise_A(sp, p) | {"label": 0})
            rows.append(featurise_A(dp, p) | {"label": 1})
        else:
            rows.append(featurise_B(sp, p) | {"label": 0})
            rows.append(featurise_B(dp, p) | {"label": 1})
    df = pd.DataFrame(rows)
    return df


def prepare_data(phase: int = 0):
    df = load_data(phase)
    if phase != 0:
        df = df.drop(columns=["key"]).reset_index(drop=True)
    X_train, X_test, y_train, y_test = _split_data(df)
    X_train_scaled, X_test_scaled = _scale_data(X_train, X_test)
    return X_train_scaled, X_test_scaled, y_train, y_test


def train_SVC(phase: int = 0):
    classifier = SVC(kernel="rbf", random_state=config.SEED)
    X_train_scaled, X_test_scaled, y_train, y_test = prepare_data(phase)
    classifier.fit(X_train_scaled, y_train)
    print("Model training complete!")
    y_pred = classifier.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {accuracy:.2%}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["SP", "DP"]))


def crossval_SVC(phase: int = 0, n_splits: int = 5):
    X, y, groups, model, cv = _setup(phase, n_splits)

    scores = cross_val_score(model, X, y, cv=cv, groups=groups, scoring="accuracy")

    print(f"CV accuracy: {scores.mean():.2%} +- {scores.std():.2%} (baseline 50.00%)")
    print("per-fold:", np.round(scores, 3))
    return scores


def importance_SVC(phase: int = 0, n_splits: int = 5):
    X, y, groups, model, _ = _setup(phase, n_splits)
    if phase == 0:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=config.SEED
        )
    else:
        train_idx, test_idx = next(GroupKFold(n_splits=n_splits).split(X, y, groups))
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    model.fit(X_train, y_train)
    r = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=20,
        random_state=config.SEED,
        scoring="accuracy",
    )

    print("\nPermutation importance (held-out):")
    for i in r.importances_mean.argsort()[::-1]:
        print(
            f"{X.columns[i]:12s} {r.importances_mean[i]:+.3f} +- {r.importances_std[i]:.3f}"
        )
    return r


def scores_SVC(phase: int = 0, n_splits: int = 5):
    X, y, groups, model, cv = _setup(phase, n_splits)
    scores = cross_val_predict(
        model, X, y, cv=cv, groups=groups, method="decision_function"
    )

    visualise_score_distribution(scores, y.to_numpy())
    return scores


def permutation_SVC(phase: int = 0, n_permutations: int = 200):
    X, y, groups, model, cv = _setup(phase)
    score, perm_scores, pvalue = permutation_test_score(
        model,
        X,
        y,
        cv=cv,
        groups=groups,
        scoring="accuracy",
        n_permutations=n_permutations,
        random_state=config.SEED,
    )
    plot_permutation_test(score, perm_scores, pvalue)
    return score, pvalue


def roc_SVC(phase: int = 0):
    X, y, groups, model, cv = _setup(phase)
    scores = cross_val_predict(
        model, X, y, cv=cv, groups=groups, method="decision_function"
    )
    fpr, tpr, _ = roc_curve(y, scores)
    auc = roc_auc_score(y, scores)
    plot_roc(fpr, tpr, auc)
    return auc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-p",
        "--phase",
        default="A",
        choices=["A", "B"],
        help="Phase of data for classification model. A: Simple IO artifacts + run parameters. B: Field physics + run parameters",
    )
    args = parser.parse_args()

    # train_SVC(int(args.phase != "A"))
    crossval_SVC(int(args.phase != "A"))

    # importance_SVC(int(args.phase != "A"))
    # visualise_phaseA_data(load_data())
    visualise_phaseB_data(load_data(phase=1))
    scores_SVC(int(args.phase != "A"))
    permutation_SVC(int(args.phase != "A"))
    roc_SVC(int(args.phase != "A"))
