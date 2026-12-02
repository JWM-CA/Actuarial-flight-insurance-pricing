"""Train a claim-frequency GLM from the 2015 US flights.csv (Python 3.10+).

    python -m pip install pandas numpy statsmodels==0.14.6 scikit-learn joblib
    python train_model.py --input flights.csv --output flight_logistic_model.pkl

Streamlit can call bundle["model"].predict(flights) on a pandas DataFrame
containing MONTH, DAY_OF_WEEK, AIRLINE, DEP_HOUR, and DISTANCE (miles).
Use integer calendar values and the airline codes in bundle["metadata"].
"""

import argparse
from importlib.metadata import version
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import gzip, pickle
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

SEED = 42
SAMPLE_SIZE = 300_000
MAX_BYTES = 50_000_000
FEATURES = ["MONTH", "DAY_OF_WEEK", "AIRLINE", "DEP_HOUR", "DISTANCE"]
FACTORS = ["MONTH", "DAY_OF_WEEK", "AIRLINE"]
FORMULA = (
    "CLAIM ~ C(MONTH) + C(DAY_OF_WEEK) + C(AIRLINE)"
    " + DEP_HOUR + I(DEP_HOUR**2) + DISTANCE"
)
# The numeric source fields are integer-valued in this file. float32 also
# represents missing values and is exact for integers in the dataset's range.
DTYPES = {
    "MONTH": "float32", "DAY_OF_WEEK": "float32", "AIRLINE": "category",
    "SCHEDULED_DEPARTURE": "float32", "DISTANCE": "float32",
    "ORIGIN_AIRPORT": "category", "DESTINATION_AIRPORT": "category",
    "ARRIVAL_DELAY": "float32", "CANCELLED": "float32",
}


def load_sample(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, usecols=list(DTYPES), dtype=DTYPES, low_memory=False)
    clock = raw["SCHEDULED_DEPARTURE"]
    valid_clock = clock.eq(2400) | (
        clock.between(0, 2359) & clock.mod(1).eq(0) & clock.mod(100).lt(60)
    )
    delay = raw["ARRIVAL_DELAY"]
    flag = raw["CANCELLED"]
    late = np.isfinite(delay) & delay.ge(120)
    claim = flag.eq(1) | late

    # Either trigger establishes a claim. A zero requires a confirmed
    # non-cancellation and an observed arrival delay.
    known_target = (flag.isna() | flag.isin([0, 1])) & (
        claim | (flag.eq(0) & np.isfinite(delay))
    )
    eligible = (
        known_target & valid_clock
        & raw["MONTH"].isin(range(1, 13))
        & raw["DAY_OF_WEEK"].isin(range(1, 8))
        & raw["AIRLINE"].str.fullmatch(r"\s*\S+\s*", na=False)
        & np.isfinite(raw["DISTANCE"]) & raw["DISTANCE"].gt(0)
    )

    # Sample positions uniformly without copying millions of feature rows.
    positions = pd.Series(np.flatnonzero(eligible.to_numpy()))
    print(f"Input flights: {len(raw):,}; eligible flights: {len(positions):,}")
    if len(positions) < SAMPLE_SIZE:
        raise ValueError(f"Need {SAMPLE_SIZE:,} eligible flights; found {len(positions):,}.")
    selected = positions.sample(n=SAMPLE_SIZE, replace=False, random_state=SEED).to_numpy()
    sample = raw.iloc[selected][["MONTH", "DAY_OF_WEEK", "AIRLINE", "DISTANCE"]].copy()
    sample["MONTH"] = sample["MONTH"].astype("int64")
    sample["DAY_OF_WEEK"] = sample["DAY_OF_WEEK"].astype("int64")
    sample["AIRLINE"] = sample["AIRLINE"].str.strip().astype("category")
    sample["DISTANCE"] = sample["DISTANCE"].astype("float64")
    # Use float64 so the squared hour cannot overflow a small integer type.
    sample["DEP_HOUR"] = ((clock.iloc[selected] // 100) % 24).astype("float64")
    sample["CLAIM"] = claim.iloc[selected].astype("int8")

    # 3자리 IATA 공항 코드만 필터링하여 노선별 평균 거리 Lookup Table 생성
    orig = raw["ORIGIN_AIRPORT"].astype(str).str.strip()
    dest = raw["DESTINATION_AIRPORT"].astype(str).str.strip()
    valid_route = (
        orig.str.fullmatch(r"[A-Z]{3}")
        & dest.str.fullmatch(r"[A-Z]{3}")
        & np.isfinite(raw["DISTANCE"])
        & raw["DISTANCE"].gt(0)
    )
    route_df = pd.DataFrame({
        "orig": orig[valid_route],
        "dest": dest[valid_route],
        "dist": raw.loc[valid_route, "DISTANCE"].astype("float64"),
    })
    grouped = route_df.groupby(["orig", "dest"], observed=True)["dist"].mean()
    route_distances = {f"{o}-{d}": round(float(val), 1) for (o, d), val in grouped.items()}
    valid_airports = sorted(set(route_df["orig"]).union(set(route_df["dest"])))
    default_distance = round(float(sample["DISTANCE"].mean()), 1)

    return sample.reset_index(drop=True), route_distances, valid_airports, default_distance


def fit_glm(data: pd.DataFrame):
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    result = smf.glm(
        FORMULA, data=data, family=sm.families.Binomial(), missing="raise",
        eval_env=-1,
    ).fit(maxiter=100)
    if not result.converged or not np.isfinite(result.params).all():
        raise RuntimeError("GLM failed to converge to finite coefficient estimates.")
    return result


def validate(sample: pd.DataFrame) -> dict:
    counts = sample["CLAIM"].value_counts()
    if len(counts) != 2 or counts.min() < 5:
        raise ValueError("Too few examples of one claim class for the 80/20 split.")
    train, test = train_test_split(
        sample, test_size=0.20, stratify=sample["CLAIM"], random_state=SEED
    )
    for column in FACTORS:
        unseen = set(test[column]).difference(train[column])
        if unseen:
            raise ValueError(f"Holdout has {column} levels absent from training: {sorted(unseen)}")
    result = fit_glm(train)
    probabilities = result.predict(test[FEATURES])
    actual = test["CLAIM"]
    train_rate = float(train["CLAIM"].mean())
    metrics = {
        "train_rows": len(train),
        "test_rows": len(test),
        "train_claim_rate": train_rate,
        "test_claim_rate": float(actual.mean()),
        "test_mean_predicted_probability": float(probabilities.mean()),
        "test_roc_auc": float(roc_auc_score(actual, probabilities)),
        "test_brier_score": float(brier_score_loss(actual, probabilities)),
        "test_constant_brier_score": float(
            brier_score_loss(actual, np.full(len(test), train_rate))
        ),
    }
    print(f"\nRandom holdout ({len(train):,} training / {len(test):,} test flights)")
    print(f"Training baseline claim rate: {train_rate:.3%}")
    print(f"Holdout observed / predicted: {actual.mean():.3%} / {probabilities.mean():.3%}")
    print(f"Holdout ROC-AUC: {metrics['test_roc_auc']:.5f}")
    print(f"Holdout Brier score (lower is better): {metrics['test_brier_score']:.6f}")
    print(f"Constant training-rate Brier score: {metrics['test_constant_brier_score']:.6f}")
    return metrics


def save_model(result, sample: pd.DataFrame, metrics: dict, route_info: tuple, output: Path) -> None:
    # Formula-based statsmodels pickles reconstruct their design information
    # from model.data.frame. Keep one example per observed level of each factor
    # so reloading preserves the original dummy columns and reference groups.
    indices = np.unique(np.concatenate([
        sample.drop_duplicates(column).index.to_numpy() for column in FACTORS
    ]))
    schema = sample.loc[indices].copy().reset_index(drop=True)
    probe = schema[FEATURES]
    expected = result.predict(probe).to_numpy()
    metadata = {
        "formula": FORMULA,
        "features": FEATURES,
        "valid_airlines": sorted(sample["AIRLINE"].unique().tolist()),
        "valid_months": sorted(sample["MONTH"].unique().tolist()),
        "valid_days_of_week": sorted(sample["DAY_OF_WEEK"].unique().tolist()),
        "valid_airports": route_info[1],
        "route_distances": route_info[0],
        "default_distance": route_info[2],
        "baseline_claim_rate": float(sample["CLAIM"].mean()),
        "sample_size": len(sample),
        "random_state": SEED,
        "holdout": metrics,
        "aic": float(result.aic),
        "summary": result.summary().as_text(),
        "versions": {p: version(p) for p in (
            "statsmodels", "patsy", "pandas", "numpy", "scipy", "scikit-learn", "joblib"
        )},
    }
    result.remove_data()
    result.model.data.frame = schema
    bundle = {"model": result, "metadata": metadata}

    # Validate a temporary artifact before replacing an existing model.
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with gzip.open(temporary, "wb") as f: pickle.dump(bundle, f)
        size = temporary.stat().st_size
        if size >= MAX_BYTES:
            raise RuntimeError(f"Model is {size:,} bytes; must be below {MAX_BYTES:,}.")
        with gzip.open(temporary, "rb") as f: loaded = pickle.load(f)
        # Match a Streamlit form, where AIRLINE is an ordinary string column.
        predictions = loaded["model"].predict(probe.astype({"AIRLINE": "object"}))
        np.testing.assert_allclose(predictions, expected, rtol=1e-12, atol=1e-14)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Saved and verified {output} ({size:,} bytes).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=Path("flights.csv"))
    parser.add_argument("--output", type=Path, default=Path("flight_logistic_model.pkl"))
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Input CSV and output model must be different files.")
    sample, route_distances, valid_airports, default_distance = load_sample(args.input)
    metrics = validate(sample)
    final = fit_glm(sample)
    print(f"\nFinal fit: {len(sample):,} flights; baseline claim rate: {sample['CLAIM'].mean():.3%}")
    print(f"Mapped {len(route_distances):,} routes across {len(valid_airports)} IATA airports.")
    print(final.summary())
    print(f"AIC: {final.aic:.2f}")
    save_model(final, sample, metrics, (route_distances, valid_airports, default_distance), args.output)


if __name__ == "__main__":
    main()
