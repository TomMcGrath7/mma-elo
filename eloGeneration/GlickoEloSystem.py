"""Per-weight-class Glicko-2 rating calculation for UFC fight histories.

Implements Mark E. Glickman's Glicko-2 rating system (scaled mu/phi units with
bounded Illinois convergence for volatility).

Data leakage note: the generated CSV files (``ufc_fighter_ratings_by_weight_class.csv``
and ``ufc_fighter_peak_ratings_by_weight_class.csv``) store only final
end-of-history ratings and career peak ratings. Joining those files back onto
historical fights leaks future outcomes; downstream backtests must walk forward
chronologically and record pre-fight ratings before applying each fight.
"""

from collections import defaultdict
import math
from pathlib import Path
import warnings

import pandas as pd

# Glicko-2 constants
DEFAULT_ELO = 1500.0
GLICKO2_SCALE = 173.7178
VOLATILITY = 0.06  # Standard starting volatility
TAU = 0.5  # System constant constraining volatility change per rating period
RD_INIT = 350.0  # Initial rating deviation (uncertainty)
RD_MIN = 30.0  # Minimum rating deviation floor for fight-by-fight updates
RATING_PERIOD_DAYS = 30.0  # Approximate rating period length in days
CONVERGENCE_TOLERANCE = 1e-6
MAX_VOLATILITY_ITERATIONS = 100
MAX_BRACKET_STEPS = 1000

RATING_COLUMNS = [
    "fighter",
    "rating",
    "rd",
    "volatility",
    "last_fight",
    "peak_rating",
    "weight_class",
]
PEAK_RATING_COLUMNS = ["fighter", "peak_rating", "weight_class"]


def normalize_text(value):
    """Collapse internal whitespace/newlines and return '' for missing/NaN values."""
    if value is None or pd.isna(value):
        return ""
    return " ".join(str(value).split())


def normalize_result(value):
    """Normalize fight result strings, collapsing repeated tokens like 'draw\\n\\n\\ndraw'."""
    text = normalize_text(value).lower()
    if not text:
        return ""
    tokens = text.split()
    if len(set(tokens)) == 1:
        return tokens[0]
    return " ".join(tokens)


def _sigmoid(x):
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def g(phi):
    """Glicko-2 opponent uncertainty dampening function."""
    return 1.0 / math.sqrt(1.0 + 3.0 * (phi ** 2) / (math.pi ** 2))


def expected_score(mu, mu_j, phi_j):
    """Expected score for player mu against opponent (mu_j, phi_j) in Glicko-2 scale."""
    return _sigmoid(g(phi_j) * (mu - mu_j))


def calculate_rd_decay(current_rd, time_inactive_months, volatility=VOLATILITY):
    """Increase RD across inactive rating periods using Glicko-2 variance growth."""
    if time_inactive_months <= 0:
        return max(min(current_rd, RD_INIT), RD_MIN)
    phi = current_rd / GLICKO2_SCALE
    new_phi = math.sqrt(phi ** 2 + time_inactive_months * (volatility ** 2))
    return max(min(new_phi * GLICKO2_SCALE, RD_INIT), RD_MIN)


def update_volatility(
    phi,
    delta,
    v,
    sigma,
    tau=TAU,
    epsilon=CONVERGENCE_TOLERANCE,
    max_iterations=MAX_VOLATILITY_ITERATIONS,
    max_bracket_steps=MAX_BRACKET_STEPS,
):
    """Compute updated Glicko-2 volatility via the bounded Illinois algorithm."""
    if phi < 0.0:
        raise ValueError("phi must be non-negative")
    if v <= 0.0:
        raise ValueError("v must be positive")
    if sigma <= 0.0:
        raise ValueError("sigma must be positive")
    if tau <= 0.0:
        raise ValueError("tau must be positive")
    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive")
    if max_iterations <= 0 or max_bracket_steps <= 0:
        raise ValueError("iteration and bracket step limits must be positive")

    a = math.log(sigma ** 2)
    phi_sq = phi ** 2
    delta_sq = delta ** 2
    tau_sq = tau ** 2

    def f(x):
        if x > 700.0:
            ratio = -0.5
        else:
            ex = math.exp(x)
            denom = phi_sq + v + ex
            ratio = ex * (delta_sq - phi_sq - v - ex) / (2.0 * denom * denom)
        return ratio - (x - a) / tau_sq

    bound_a = a
    if delta_sq > phi_sq + v:
        bound_b = math.log(delta_sq - phi_sq - v)
    else:
        k = 1
        while f(a - k * tau) < 0.0:
            if k >= max_bracket_steps:
                raise RuntimeError(
                    f"Glicko-2 volatility bracketing exceeded {max_bracket_steps} steps"
                )
            k += 1
        bound_b = a - k * tau

    f_a = f(bound_a)
    f_b = f(bound_b)

    for _ in range(max_iterations):
        if abs(bound_b - bound_a) <= epsilon:
            return math.exp(bound_a / 2.0)
        denom = f_b - f_a
        if denom == 0.0:
            return math.exp(bound_a / 2.0)
        bound_c = bound_a + (bound_a - bound_b) * f_a / denom
        f_c = f(bound_c)
        if f_c == 0.0:
            return math.exp(bound_c / 2.0)
        if f_c * f_b < 0.0:
            bound_a, f_a = bound_b, f_b
        else:
            f_a /= 2.0
        bound_b, f_b = bound_c, f_c

    if abs(bound_b - bound_a) <= epsilon:
        return math.exp(bound_a / 2.0)
    raise RuntimeError(
        f"Glicko-2 volatility failed to converge within {max_iterations} iterations"
    )


def update_glicko2_player(
    rating,
    rd,
    volatility,
    opponents,
    tau=TAU,
    epsilon=CONVERGENCE_TOLERANCE,
    max_iterations=MAX_VOLATILITY_ITERATIONS,
    max_bracket_steps=MAX_BRACKET_STEPS,
):
    """Apply Glicko-2 Steps 1-8 for one player against [(opp_rating, opp_rd, score), ...]."""
    if rd <= 0.0:
        raise ValueError("rd must be positive")
    if volatility <= 0.0:
        raise ValueError("volatility must be positive")

    mu = (rating - DEFAULT_ELO) / GLICKO2_SCALE
    phi = rd / GLICKO2_SCALE

    if not opponents:
        phi_prime = math.sqrt(phi ** 2 + volatility ** 2)
        return rating, GLICKO2_SCALE * phi_prime, volatility

    inv_v = 0.0
    perf_sum = 0.0
    for opp_rating, opp_rd, score in opponents:
        if opp_rd <= 0.0:
            raise ValueError("opponent rd must be positive")
        mu_j = (opp_rating - DEFAULT_ELO) / GLICKO2_SCALE
        phi_j = opp_rd / GLICKO2_SCALE
        g_j = g(phi_j)
        e_j = expected_score(mu, mu_j, phi_j)
        inv_v += (g_j ** 2) * e_j * (1.0 - e_j)
        perf_sum += g_j * (score - e_j)

    if inv_v <= 1e-18:
        phi_prime = math.sqrt(phi ** 2 + volatility ** 2)
        return rating, GLICKO2_SCALE * phi_prime, volatility

    v = 1.0 / inv_v
    delta = v * perf_sum
    sigma_prime = update_volatility(
        phi,
        delta,
        v,
        volatility,
        tau=tau,
        epsilon=epsilon,
        max_iterations=max_iterations,
        max_bracket_steps=max_bracket_steps,
    )
    phi_star = math.sqrt(phi ** 2 + sigma_prime ** 2)
    phi_prime = 1.0 / math.sqrt(1.0 / (phi_star ** 2) + 1.0 / v)
    mu_prime = mu + (phi_prime ** 2) * perf_sum

    new_rating = GLICKO2_SCALE * mu_prime + DEFAULT_ELO
    new_rd = GLICKO2_SCALE * phi_prime
    return new_rating, new_rd, sigma_prime


def _new_fighter_state():
    return {
        "rating": DEFAULT_ELO,
        "rd": RD_INIT,
        "volatility": VOLATILITY,
        "last_fight": None,
        "peak_rating": DEFAULT_ELO,
    }


def _make_ratings_store():
    return defaultdict(lambda: defaultdict(_new_fighter_state))


def update_fight(
    ratings_store,
    fighter_1,
    fighter_2,
    weight_class,
    event_date,
    score_1,
    score_2,
    tau=TAU,
):
    """Update both fighters simultaneously using pre-fight Glicko-2 ratings and RDs."""
    f1_data = ratings_store[weight_class][fighter_1]
    f2_data = ratings_store[weight_class][fighter_2]

    # Apply RD growth for inactive rating periods beyond the current fight's period.
    for state in (f1_data, f2_data):
        if state["last_fight"] is not None and pd.notna(event_date):
            elapsed_periods = max((event_date - state["last_fight"]).days / RATING_PERIOD_DAYS, 0.0)
            if elapsed_periods > 1.0:
                state["rd"] = calculate_rd_decay(
                    state["rd"], elapsed_periods - 1.0, state["volatility"]
                )

    f1_pre = (f1_data["rating"], f1_data["rd"], f1_data["volatility"])
    f2_pre = (f2_data["rating"], f2_data["rd"], f2_data["volatility"])

    f1_rating, f1_rd, f1_sigma = update_glicko2_player(
        f1_pre[0], f1_pre[1], f1_pre[2], [(f2_pre[0], f2_pre[1], score_1)], tau=tau
    )
    f2_rating, f2_rd, f2_sigma = update_glicko2_player(
        f2_pre[0], f2_pre[1], f2_pre[2], [(f1_pre[0], f1_pre[1], score_2)], tau=tau
    )

    f1_data["rating"] = f1_rating
    f1_data["rd"] = max(min(f1_rd, RD_INIT), RD_MIN)
    f1_data["volatility"] = f1_sigma
    f1_data["last_fight"] = event_date
    f1_data["peak_rating"] = max(f1_data["peak_rating"], f1_rating)

    f2_data["rating"] = f2_rating
    f2_data["rd"] = max(min(f2_rd, RD_INIT), RD_MIN)
    f2_data["volatility"] = f2_sigma
    f2_data["last_fight"] = event_date
    f2_data["peak_rating"] = max(f2_data["peak_rating"], f2_rating)


def sort_fights_chronologically(df, newest_first=True):
    """Parse dates, drop invalid NaT rows with a warning, and sort stably oldest-first.

    UFCStats orders both events and bouts within an event newest-first, so reversing
    before a stable mergesort on event_date replays same-day cards in bout order.
    """
    ordered = df.copy()
    ordered["event_date"] = pd.to_datetime(ordered["event_date"], errors="coerce")

    invalid_mask = ordered["event_date"].isna()
    if invalid_mask.any():
        dropped = int(invalid_mask.sum())
        warnings.warn(
            f"Dropping {dropped} fight row(s) with unparseable or missing event_date.",
            UserWarning,
            stacklevel=2,
        )
        ordered = ordered.loc[~invalid_mask].copy()

    if newest_first:
        ordered = ordered.iloc[::-1].reset_index(drop=True)
    else:
        ordered = ordered.reset_index(drop=True)

    return ordered.sort_values(by="event_date", ascending=True, kind="mergesort").reset_index(
        drop=True
    )


def process_fights(df, newest_first=True, tau=TAU):
    """Process a fights DataFrame into end-of-history and career-peak rating tables."""
    ordered = sort_fights_chronologically(df, newest_first=newest_first)
    ratings_store = _make_ratings_store()

    for _, fight in ordered.iterrows():
        fighter_1 = normalize_text(fight.get("fighter_1"))
        fighter_2 = normalize_text(fight.get("fighter_2"))
        if not fighter_1 or not fighter_2:
            continue

        weight_class = normalize_text(fight.get("weight_class")) or "Unknown"
        result = normalize_result(fight.get("result"))
        event_date = fight["event_date"]

        if result == "win":
            update_fight(ratings_store, fighter_1, fighter_2, weight_class, event_date, 1.0, 0.0, tau=tau)
        elif result == "loss":
            update_fight(ratings_store, fighter_1, fighter_2, weight_class, event_date, 0.0, 1.0, tau=tau)
        elif result == "draw":
            update_fight(ratings_store, fighter_1, fighter_2, weight_class, event_date, 0.5, 0.5, tau=tau)
        elif result in {"nc", "no contest"}:
            continue
        elif result:
            warnings.warn(
                f"Skipping fight row with unrecognized result {result!r}.",
                UserWarning,
                stacklevel=2,
            )

    rows = []
    for weight_class, fighter_data in ratings_store.items():
        for fighter, state in fighter_data.items():
            rows.append(
                {
                    "fighter": fighter,
                    "rating": state["rating"],
                    "rd": state["rd"],
                    "volatility": state["volatility"],
                    "last_fight": state["last_fight"],
                    "peak_rating": state["peak_rating"],
                    "weight_class": weight_class,
                }
            )

    if not rows:
        return (
            pd.DataFrame(columns=RATING_COLUMNS),
            pd.DataFrame(columns=PEAK_RATING_COLUMNS),
        )

    final_ratings_df = (
        pd.DataFrame(rows, columns=RATING_COLUMNS)
        .sort_values(by=["weight_class", "rating"], ascending=[True, False], kind="mergesort")
        .reset_index(drop=True)
    )
    final_peak_ratings_df = (
        final_ratings_df[PEAK_RATING_COLUMNS]
        .sort_values(by=["weight_class", "peak_rating"], ascending=[True, False], kind="mergesort")
        .reset_index(drop=True)
    )
    return final_ratings_df, final_peak_ratings_df


def main(input_path=None, ratings_output_path=None, peak_output_path=None):
    data_dir = Path(__file__).resolve().parent
    input_csv = Path(input_path) if input_path is not None else data_dir / "ufcfights.csv"
    ratings_csv = (
        Path(ratings_output_path)
        if ratings_output_path is not None
        else data_dir / "ufc_fighter_ratings_by_weight_class.csv"
    )
    peak_csv = (
        Path(peak_output_path)
        if peak_output_path is not None
        else data_dir / "ufc_fighter_peak_ratings_by_weight_class.csv"
    )

    df = pd.read_csv(input_csv)
    final_ratings_df, final_peak_ratings_df = process_fights(df)

    final_ratings_df.to_csv(ratings_csv, index=False)
    final_peak_ratings_df.to_csv(peak_csv, index=False)
    print(
        f"Ratings updated and saved to {ratings_csv} and peak ratings saved to {peak_csv}. "
        "Note: these files contain end-of-history/peak ratings and must not be joined onto "
        "historical fights without walking forward chronologically."
    )


if __name__ == "__main__":
    main()
