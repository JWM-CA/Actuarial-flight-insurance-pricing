import calendar
import gzip
import logging
import pickle
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().with_name("flight_logistic_model.pkl")
KM_PER_MILE = 1.60934

TEAL = "#16716A"
SLATE = "#334155"
AMBER = "#D97706"

AIRLINE_NAMES = {
    "AA": "American Airlines",
    "AS": "Alaska Airlines",
    "B6": "JetBlue Airways",
    "DL": "Delta Air Lines",
    "EV": "ExpressJet Airlines",
    "F9": "Frontier Airlines",
    "HA": "Hawaiian Airlines",
    "MQ": "American Eagle",
    "NK": "Spirit Airlines",
    "OO": "SkyWest Airlines",
    "UA": "United Airlines",
    "US": "US Airways",
    "VX": "Virgin America",
    "WN": "Southwest Airlines",
}

AIRPORT_CITIES = {
    "ABQ": "Albuquerque",
    "ANC": "Anchorage",
    "ATL": "Atlanta",
    "AUS": "Austin",
    "BDL": "Hartford",
    "BHM": "Birmingham",
    "BNA": "Nashville",
    "BOI": "Boise",
    "BOS": "Boston",
    "BUF": "Buffalo",
    "BUR": "Burbank",
    "BWI": "Baltimore",
    "CHS": "Charleston",
    "CLE": "Cleveland",
    "CLT": "Charlotte",
    "CMH": "Columbus",
    "CVG": "Cincinnati",
    "DAL": "Dallas",
    "DCA": "Washington",
    "DEN": "Denver",
    "DFW": "Dallas/Fort Worth",
    "DTW": "Detroit",
    "ELP": "El Paso",
    "EWR": "Newark",
    "FLL": "Fort Lauderdale",
    "GEG": "Spokane",
    "GRR": "Grand Rapids",
    "GSO": "Greensboro",
    "HNL": "Honolulu",
    "HOU": "Houston",
    "IAD": "Washington",
    "IAH": "Houston",
    "IND": "Indianapolis",
    "JAX": "Jacksonville",
    "JFK": "New York",
    "KOA": "Kona",
    "LAS": "Las Vegas",
    "LAX": "Los Angeles",
    "LGA": "New York",
    "LIH": "Lihue",
    "LIT": "Little Rock",
    "MCI": "Kansas City",
    "MCO": "Orlando",
    "MDW": "Chicago",
    "MEM": "Memphis",
    "MIA": "Miami",
    "MKE": "Milwaukee",
    "MSN": "Madison",
    "MSP": "Minneapolis",
    "MSY": "New Orleans",
    "OAK": "Oakland",
    "OGG": "Kahului",
    "OKC": "Oklahoma City",
    "OMA": "Omaha",
    "ONT": "Ontario",
    "ORD": "Chicago",
    "ORF": "Norfolk",
    "PBI": "West Palm Beach",
    "PDX": "Portland",
    "PHL": "Philadelphia",
    "PHX": "Phoenix",
    "PIT": "Pittsburgh",
    "PVD": "Providence",
    "RDU": "Raleigh",
    "RIC": "Richmond",
    "RNO": "Reno",
    "ROC": "Rochester",
    "RSW": "Fort Myers",
    "SAN": "San Diego",
    "SAT": "San Antonio",
    "SAV": "Savannah",
    "SDF": "Louisville",
    "SEA": "Seattle",
    "SFO": "San Francisco",
    "SJC": "San Jose",
    "SJU": "San Juan",
    "SLC": "Salt Lake City",
    "SMF": "Sacramento",
    "SNA": "Santa Ana",
    "STL": "St. Louis",
    "SYR": "Syracuse",
    "TPA": "Tampa",
    "TUL": "Tulsa",
    "TUS": "Tucson",
}

REQUIRED_METADATA = {
    "valid_airlines",
    "valid_months",
    "valid_days_of_week",
    "valid_airports",
    "route_distances",
    "default_distance",
    "baseline_claim_rate",
    "sample_size",
    "aic",
    "summary",
    "holdout",
}

APP_CSS = """
<style>
.stApp {
    font-size: 0.94rem;
    --flight-teal: #16716A;
    --flight-slate: #334155;
    --flight-amber: #D97706;
}

[data-testid="stMainBlockContainer"] {
    max-width: 1180px;
    padding-top: 3.8rem;
    padding-bottom: 2.5rem;
}

.stApp [data-testid="stMarkdownContainer"] p {
    font-size: 0.94rem;
    line-height: 1.5;
}

.stApp h1, .stApp h2, .stApp h3 {
    color: var(--text-color, #334155);
    letter-spacing: -0.025em;
}

.stApp h1 {
    font-size: clamp(1.95rem, 4vw, 2.8rem);
    line-height: 1.12;
}

.stApp h2 { font-size: 1.4rem; }
.stApp h3 { font-size: 1.15rem; }

.flight-brand {
    color: var(--flight-teal);
    font-size: 0.78rem;
    font-weight: 750;
    letter-spacing: 0.10em;
    padding-bottom: 0.6rem;
    border-bottom: 2px solid var(--flight-teal);
}

.route-distance-pill {
    margin-top: -0.35rem;
    margin-bottom: 0.55rem;
    font-size: 0.83rem;
    color: #475569;
}

.route-distance-pill strong {
    color: #0F172A;
    font-weight: 650;
}

.stApp [data-testid="stMetricLabel"],
.stApp [data-testid="stMetricLabel"] p {
    font-size: 0.81rem;
    font-weight: 600;
    line-height: 1.25;
}

.stApp [data-testid="stMetricValue"],
.stApp [data-testid="stMetricValue"] > div {
    font-size: 1.45rem;
    font-weight: 650;
    line-height: 1.2;
    letter-spacing: -0.035em;
    font-variant-numeric: tabular-nums;
}

.stApp [data-testid="stMetricDelta"] {
    font-size: 0.78rem;
}

.flight-trigger {
    box-sizing: border-box;
    width: 100%;
    margin-top: 0.55rem;
    margin-bottom: 0.25rem;
    padding: 0.85rem 1rem;
    border-left: 3px solid var(--flight-amber);
    border-radius: 0 0.5rem 0.5rem 0;
    background: #FFF7E9;
    color: #334155;
    line-height: 1.45;
}

.flight-trigger strong {
    display: block;
    font-size: 0.88rem;
    margin-bottom: 0.28rem;
}

.flight-trigger span {
    display: block;
    font-size: 0.88rem;
}

.st-key-gross_quote {
    background: #16716A;
    border-left: 4px solid #D97706;
    border-radius: 0.7rem;
    padding: 0.9rem 1.05rem;
}

.st-key-gross_quote [data-testid="stMetricLabel"],
.st-key-gross_quote [data-testid="stMetricLabel"] p {
    color: #E3F4F0;
}

.st-key-gross_quote [data-testid="stMetricValue"],
.st-key-gross_quote [data-testid="stMetricValue"] > div {
    color: white;
    font-size: 1.95rem;
    font-weight: 750;
}

@media (max-width: 640px) {
    [data-testid="stMainBlockContainer"] {
        padding-top: 3rem;
        padding-left: 1rem;
        padding-right: 1rem;
    }
}
</style>
"""


@st.cache_resource(show_spinner="Loading the fitted pricing model…")
def load_bundle(path: Path, file_size: int, mtime_ns: int):
    with gzip.open(path, "rb") as f:
        bundle = pickle.load(f)
    model = bundle["model"]
    meta = bundle["metadata"]

    if not callable(getattr(model, "predict", None)):
        raise ValueError("The bundle does not contain a fitted prediction model.")

    missing = REQUIRED_METADATA.difference(meta)
    if missing:
        raise ValueError(f"Missing metadata fields: {', '.join(sorted(missing))}")

    if {"test_roc_auc", "test_brier_score"}.difference(meta["holdout"]):
        raise ValueError("The bundle is missing holdout validation metrics.")

    if not isinstance(meta["route_distances"], dict):
        raise ValueError("Route distances must be a dictionary keyed by ORIG-DEST.")

    if len(set(meta["valid_airports"])) < 2:
        raise ValueError("At least two distinct airports are required.")

    if not len(meta["valid_airlines"]):
        raise ValueError("The model has no available airline codes.")

    for key, upper in (("valid_months", 12), ("valid_days_of_week", 7)):
        levels = [int(value) for value in meta[key]]
        if not levels or any(value < 1 or value > upper for value in levels):
            raise ValueError(f"Invalid calendar levels in {key}.")

    default_distance = float(meta["default_distance"])
    if not np.isfinite(default_distance) or default_distance <= 0:
        raise ValueError("The default route distance must be finite and positive.")

    if not 0 <= float(meta["baseline_claim_rate"]) <= 1:
        raise ValueError("The baseline claim rate must be between zero and one.")

    return model, meta


def airline_label(code: str) -> str:
    name = AIRLINE_NAMES.get(code)
    return f"{code} · {name}" if name else code


def airport_label(code: str) -> str:
    city = AIRPORT_CITIES.get(code)
    return f"{code} ({city})" if city else code


def predict_by_hour(model, month, weekday, airline, distance_miles) -> pd.DataFrame:
    """Score all 24 local departure hours using the GLM's original feature units."""
    hours = np.arange(24, dtype="int64")
    flights = pd.DataFrame({
        "MONTH": np.full(24, month, dtype="int64"),
        "DAY_OF_WEEK": np.full(24, weekday, dtype="int64"),
        "AIRLINE": pd.Series([str(airline)] * 24, dtype="object"),
        "DEP_HOUR": hours.astype("float64"),
        "DISTANCE": np.full(24, distance_miles, dtype="float64"),
    })
    probabilities = np.asarray(model.predict(flights), dtype=float)
    if probabilities.shape != (24,) or not np.all(
        np.isfinite(probabilities) & (probabilities >= 0) & (probabilities <= 1)
    ):
        raise ValueError("Expected one valid claim probability for each departure hour.")

    return pd.DataFrame({
        "hour": hours,
        "departure": [f"{hour:02d}:00" for hour in hours],
        "probability": probabilities,
    })


def show_sidebar(meta) -> None:
    with st.sidebar:
        st.header("Project profile")
        st.markdown("**Joowon Moon**")
        st.write("B.A. Double Major in Statistics & Economics")
        st.write("McGill University")

        st.divider()
        st.subheader("Data & methodology")
        st.write("2015 U.S. DOT Flight Delays Dataset")
        st.write(f"Stratified sample · {int(meta['sample_size']):,} flights")
        st.write(
            "A binomial GLM with a logit link estimates the probability of one "
            "claim per flight. A cancellation or an arrival delay of at least "
            "120 minutes triggers the fixed benefit."
        )
        st.caption(
            "Airline, departure month and weekday are categorical. The model "
            "includes a linear distance term and both linear and quadratic "
            "terms for scheduled departure hour."
        )

        st.divider()
        st.subheader("Actuarial disclaimer")
        st.caption(
            "This educational portfolio prototype illustrates actuarial pricing. "
            "It does not provide a commercial insurance quote or issue coverage."
        )


def show_risk_curve(curve, hour, baseline) -> None:
    st.subheader("Claim risk by departure hour")
    st.caption(
        "Each point represents the same airline, route, month and weekday at a "
        "different scheduled departure hour. Hover over a point to see its estimate."
    )
    x = alt.X(
        "hour:Q",
        title="Scheduled departure hour (local)",
        scale=alt.Scale(domain=[0, 23], nice=False),
        axis=alt.Axis(values=[0, 3, 6, 9, 12, 15, 18, 21, 23], format="d"),
    )
    y = alt.Y(
        "probability:Q",
        title="Predicted claim probability",
        axis=alt.Axis(format=".1%"),
        scale=alt.Scale(zero=True),
    )

    base = alt.Chart(curve).encode(
        x=x,
        y=y,
        tooltip=[
            alt.Tooltip("departure:N", title="Local departure"),
            alt.Tooltip("probability:Q", title="Claim probability", format=".3%"),
        ],
    )

    line = base.mark_line(color=TEAL, strokeWidth=3, point=True)
    selected = base.transform_filter(alt.datum.hour == hour).mark_point(
        size=145,
        filled=True,
        fill=AMBER,
        stroke="white",
        strokeWidth=1.5,
        opacity=1,
    )
    reference = (
        alt.Chart(pd.DataFrame({"baseline": [baseline]}))
        .mark_rule(color=SLATE, strokeDash=[5, 5], opacity=0.8)
        .encode(
            y=alt.Y("baseline:Q", title="Predicted claim probability"),
            tooltip=[
                alt.Tooltip("baseline:Q", title="Training baseline", format=".3%"),
            ],
        )
    )

    chart = (reference + line + selected).properties(height=285)
    st.altair_chart(chart, use_container_width=True)
    st.caption(
        f"Amber point · selected departure at {hour:02d}:00 local. "
        f"Dashed line · training sample claim rate of {baseline:.2%}."
    )


def main():
    st.set_page_config(
        page_title="Meridian | Flight insurance pricing",
        page_icon="✈",
        layout="wide",
    )
    st.markdown(APP_CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="flight-brand">MERIDIAN / ACTUARIAL PRICING PORTFOLIO</div>',
        unsafe_allow_html=True,
    )
    st.title("Flight delay & cancellation cover")
    st.write(
        "Estimate the cost of a fixed benefit for one US flight. Choose the "
        "itinerary, payout and loading to see the single-flight premium in USD."
    )

    try:
        stat = MODEL_PATH.stat()
        model, meta = load_bundle(MODEL_PATH, stat.st_size, stat.st_mtime_ns)
    except FileNotFoundError:
        st.error("Place flight_logistic_model.pkl beside app.py, then refresh the page.")
        st.stop()
    except (gzip.BadGzipFile, EOFError, pickle.UnpicklingError):
        st.error(
            "The model file could not be decoded. Use the complete gzip-compressed "
            "pickle produced by the training script."
        )
        st.stop()
    except Exception as exc:
        logging.exception("Unable to load the flight model")
        st.error(
            f"Unable to load the fitted model: {exc}. Check the bundle and the "
            "training environment's package versions, including statsmodels==0.14.6."
        )
        st.stop()

    show_sidebar(meta)

    airlines = sorted(set(meta["valid_airlines"]))
    route_distances = meta["route_distances"]
    known_airports = sorted({
        code
        for route_key in route_distances
        for code in route_key.split("-")
        if code in AIRPORT_CITIES
    })
    months = sorted({int(month) for month in meta["valid_months"]})
    weekdays = sorted({int(day) for day in meta["valid_days_of_week"]})

    flight_col, policy_col = st.columns([3, 2], gap="medium")

    with flight_col.container(border=True):
        st.subheader("Flight inputs")
        airline = st.selectbox("Operating airline", airlines, format_func=airline_label)

        left, right = st.columns(2)
        origin = left.selectbox(
            "Origin airport",
            known_airports,
            index=known_airports.index("JFK") if "JFK" in known_airports else 0,
            format_func=airport_label,
        )
        destinations = [
            airport
            for airport in known_airports
            if airport != origin and f"{origin}-{airport}" in route_distances
        ]
        if not destinations:
            destinations = [airport for airport in known_airports if airport != origin]
        destination = right.selectbox(
            "Destination airport",
            destinations,
            index=destinations.index("LAX") if "LAX" in destinations else 0,
            format_func=airport_label,
        )

        route = f"{origin}-{destination}"
        mapped_distance = meta["route_distances"].get(route)
        fallback = mapped_distance is None

        try:
            distance_miles = float(
                meta["default_distance"] if fallback else mapped_distance
            )
            if not np.isfinite(distance_miles) or distance_miles <= 0:
                raise ValueError("Route distance must be finite and positive.")
        except (TypeError, ValueError):
            st.error(f"The model bundle contains an invalid distance for {route}.")
            st.stop()

        # Kilometers are for display only. DISTANCE was fitted in miles.
        distance_km = distance_miles * KM_PER_MILE
        if fallback:
            st.markdown(
                f'<div class="route-distance-pill">Route distance: <strong>{distance_km:,.0f} km</strong> '
                f'(default fallback; no direct {origin} → {destination} sample)</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="route-distance-pill">Route distance: <strong>{distance_km:,.0f} km</strong></div>',
                unsafe_allow_html=True,
            )

        m_col, d_col, h_col = st.columns(3)
        month = m_col.selectbox(
            "Departure month",
            months,
            format_func=lambda value: f"{value} · {calendar.month_name[value]}",
        )
        weekday = d_col.selectbox(
            "Day of week",
            weekdays,
            format_func=lambda value: f"{value} · {calendar.day_name[value - 1]}",
        )
        hour = h_col.selectbox(
            "Departure hour (local)",
            range(24),
            index=12,
            format_func=lambda value: f"{value:02d}:00",
        )

    with policy_col.container(border=True):
        st.subheader("Insurance pricing inputs")
        payout = st.number_input(
            "Fixed payout / ticket value (USD)",
            min_value=0.0,
            value=300.0,
            step=25.0,
            format="%.2f",
            help="Amount paid once when either covered event occurs.",
        )
        loading = st.number_input(
            "Expense & risk loading (%)",
            min_value=0.0,
            value=25.0,
            step=1.0,
            format="%.2f",
            help="A 25% loading multiplies the expected loss by 1.25.",
        )
        st.markdown(
            f"""
            <div class="flight-trigger">
                <strong>Policy trigger & coverage</strong>
                <span>Cancellation or arrival delay ≥ 120 minutes</span>
                <span>→ 100% of the fixed payout: <b>${payout:,.2f}</b></span>
                <span>One payment per covered flight.</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    try:
        curve = predict_by_hour(model, month, weekday, airline, distance_miles)
    except Exception:
        logging.exception("The GLM could not score the selected flight")
        st.error(
            "The model could not score this selection. Check that the airline and "
            "calendar levels in the metadata match the fitted GLM."
        )
        st.stop()

    probability = float(curve["probability"].iat[hour])
    baseline = float(meta["baseline_claim_rate"])
    pure_premium = probability * payout
    loading_amount = pure_premium * loading / 100
    gross_premium = pure_premium * (1 + loading / 100)

    st.subheader("Single-flight quote")
    st.caption(
        f"{airline} · {origin} → {destination} · {distance_km:,.0f} km · "
        f"{calendar.month_name[month]} · {calendar.day_name[weekday - 1]} · "
        f"{hour:02d}:00 local departure"
    )

    price, loss, risk = st.columns([1.12, 1, 1], gap="medium")
    with price.container(key="gross_quote"):
        st.metric("Gross premium (USD)", f"${gross_premium:,.2f}")
    with loss.container(border=True):
        st.metric("Expected loss / pure premium", f"${pure_premium:,.2f}")
    with risk.container(border=True):
        st.metric(
            "Predicted claim probability",
            f"{probability:.2%}",
            delta=f"{100 * (probability - baseline):+.2f} pp vs baseline",
            delta_color="off",
        )
        st.caption(f"Training baseline: {baseline:.2%}")

    with st.expander("How this premium is calculated"):
        distance_source = "Saved fallback distance" if fallback else "Mapped route distance"
        steps = pd.DataFrame([
            {
                "Step": "1. Route distance",
                "Calculation": f"{origin} → {destination} · {distance_source}",
                "Result": f"{distance_km:,.0f} km ({distance_miles:,.1f} mi)",
            },
            {
                "Step": "2. Claim probability",
                "Calculation": f"Fitted binomial GLM at {hour:02d}:00 local departure",
                "Result": f"{probability:.4%}",
            },
            {
                "Step": "3. Expected loss",
                "Calculation": f"{probability:.4%} × ${payout:,.2f}",
                "Result": f"${pure_premium:,.2f}",
            },
            {
                "Step": "4. Expense & risk loading",
                "Calculation": f"${pure_premium:,.4f} × {loading:g}%",
                "Result": f"${loading_amount:,.2f}",
            },
            {
                "Step": "5. Gross premium",
                "Calculation": f"${pure_premium:,.4f} × (1 + {loading:g}/100)",
                "Result": f"${gross_premium:,.2f}",
            },
        ])
        st.dataframe(steps, hide_index=True, use_container_width=True)
        st.caption(
            "The GLM uses the original distance in miles. The interface converts "
            "it to kilometers at 1.60934 km per mile. All pricing calculations use "
            "unrounded values."
        )

    st.divider()
    show_risk_curve(curve, hour, baseline)

    with st.expander("Model diagnostics"):
        holdout = meta["holdout"]
        auc, brier, aic, size = st.columns(4)
        auc.metric("Holdout ROC-AUC", f"{holdout['test_roc_auc']:.4f}")
        brier.metric("Holdout Brier score", f"{holdout['test_brier_score']:.5f}")
        aic.metric("Full-fit AIC", f"{meta['aic']:,.1f}")
        size.metric("Training sample size", f"{int(meta['sample_size']):,}")

        st.caption(
            "ROC-AUC measures how well the model ranks flights by claim risk. "
            "The Brier score measures mean squared probability error on the holdout."
        )
        st.markdown("**Binomial GLM regression summary**")
        st.code(str(meta["summary"]), language=None)


if __name__ == "__main__":
    main()
