import datetime as dt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from datasets import load_dataset
from scipy import stats

# =============================================================================
# PAGE CONFIGURATION
# =============================================================================
st.set_page_config(
    page_title="White-Collar AI Job Losses: Forecast & Bootstrap Lab",
    page_icon="📊",
    layout="wide",
)

WHITE_COLLAR_KEYWORDS = [
    "bank", "finance", "financial", "fintech", "insurance",
    "information", "tech", "software", "saas", "it", "internet",
    "telecom", "media", "publish", "advertis", "marketing",
    "consult", "professional", "legal", "account", "business",
    "hr", "human resource", "data", "cloud", "cyber", "edtech",
    "gaming", "entertainment", "corporate", "service",
]


# =============================================================================
# DATA LOADING & CLEANING
# =============================================================================
def _find_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    for cand in candidates:
        for low, orig in lower_map.items():
            if cand in low:
                return orig
    return None


@st.cache_data(show_spinner="Loading aiimpacted/ai-job-losses from Hugging Face...")
def load_ai_layoffs() -> tuple[pd.DataFrame, dict[str, str | None]]:
    ds = load_dataset("aiimpacted/ai-job-losses", split="train")
    raw = ds.to_pandas()

    col_map = {
        "company": _find_col(raw, ["company", "employer", "organization", "firm"]),
        "jobs": _find_col(raw, ["jobs_affected", "jobs", "headcount", "layoffs", "count"]),
        "date": _find_col(raw, ["date", "event_date", "announced", "announcement_date"]),
        "industry": _find_col(raw, ["industry", "sector", "category"]),
        "country": _find_col(raw, ["country", "region", "location"]),
        "event_type": _find_col(raw, ["event_type", "type", "action"]),
        "quote": _find_col(raw, ["quote", "statement", "reason"]),
        "quote_by": _find_col(raw, ["quote_by", "speaker", "attributed_to"]),
    }

    df = pd.DataFrame(index=raw.index)
    df["company"] = raw[col_map["company"]].astype(str) if col_map["company"] else "Unknown"
    df["jobs_affected"] = (
        pd.to_numeric(raw[col_map["jobs"]], errors="coerce") if col_map["jobs"] else np.nan
    )
    df["date"] = (
        pd.to_datetime(raw[col_map["date"]], errors="coerce") if col_map["date"] else pd.NaT
    )
    df["industry"] = (
        raw[col_map["industry"]].fillna("Unspecified").astype(str)
        if col_map["industry"]
        else "Unspecified"
    )
    df["country"] = (
        raw[col_map["country"]].fillna("Unspecified").astype(str)
        if col_map["country"]
        else "Unspecified"
    )
    df["event_type"] = (
        raw[col_map["event_type"]].fillna("layoff").astype(str)
        if col_map["event_type"]
        else "layoff"
    )
    df["quote"] = (
        raw[col_map["quote"]].fillna("").astype(str) if col_map["quote"] else ""
    )
    df["quote_by"] = (
        raw[col_map["quote_by"]].fillna("").astype(str) if col_map["quote_by"] else ""
    )

    df = df.sort_values("date", na_position="last").reset_index(drop=True)
    return df, col_map


def is_white_collar_industry(name: str) -> bool:
    low = str(name).lower()
    return any(kw in low for kw in WHITE_COLLAR_KEYWORDS)


# =============================================================================
# STATISTICAL HELPERS (DOMAIN #8: TEXTBOOK VS BOOTSTRAP)
# =============================================================================
def textbook_t_ci(x: np.ndarray, alpha: float = 0.05) -> tuple[float, float, float]:
    n = len(x)
    mean = float(np.mean(x))
    se = float(np.std(x, ddof=1) / np.sqrt(n))
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
    return mean, mean - t_crit * se, mean + t_crit * se


def bootstrap_ci(
    x: np.ndarray,
    stat_fn,
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    n = len(x)
    obs = float(stat_fn(x))

    # Vectorized resampling for fast execution
    idx = rng.integers(0, n, size=(n_boot, n))
    samples = x[idx]
    boot_stats = np.apply_along_axis(stat_fn, 1, samples)

    # 1. Percentile CI
    pct_low = float(np.percentile(boot_stats, 100 * (alpha / 2)))
    pct_high = float(np.percentile(boot_stats, 100 * (1 - alpha / 2)))

    # 2. BCa (Bias-Corrected and Accelerated) CI
    prop_less = np.clip(np.mean(boot_stats < obs), 1 / (n_boot + 1), 1 - 1 / (n_boot + 1))
    z0 = float(stats.norm.ppf(prop_less))

    # Jackknife acceleration
    jack = np.array([stat_fn(np.delete(x, i)) for i in range(n)], dtype=float)
    jack_mean = np.mean(jack)
    diffs = jack_mean - jack
    denom = 6.0 * (np.sum(diffs**2) ** 1.5)
    accel = float(np.sum(diffs**3) / denom) if denom > 1e-12 else 0.0

    z_lo = stats.norm.ppf(alpha / 2)
    z_hi = stats.norm.ppf(1 - alpha / 2)

    def _bca_quantile(z_val: float) -> float:
        adj_denom = 1.0 - accel * (z0 + z_val)
        if abs(adj_denom) < 1e-9:
            return float(stats.norm.cdf(z_val))
        return float(np.clip(stats.norm.cdf(z0 + (z0 + z_val) / adj_denom), 0.0005, 0.9995))

    bca_low = float(np.quantile(boot_stats, _bca_quantile(z_lo)))
    bca_high = float(np.quantile(boot_stats, _bca_quantile(z_hi)))

    return {
        "observed": obs,
        "boot_stats": boot_stats,
        "pct_low": pct_low,
        "pct_high": pct_high,
        "bca_low": bca_low,
        "bca_high": bca_high,
        "boot_skew": float(stats.skew(boot_stats)),
        "boot_se": float(np.std(boot_stats, ddof=1)),
    }


def run_subsample_disagreement_study(
    x: np.ndarray,
    sample_sizes: list[int],
    n_trials: int = 300,
    n_boot_inner: int = 400,
    alpha: float = 0.05,
    seed: int = 123,
) -> pd.DataFrame:
    """
    Treats the empirical dataset as a pseudo-population and evaluates how often
    textbook t-intervals vs Bootstrap percentile intervals:
      (1) cover the true population mean,
      (2) produce impossible negative lower bounds, and
      (3) differ in width and asymmetry.
    """
    rng = np.random.default_rng(seed)
    true_mean = float(np.mean(x))
    rows = []

    for n in sample_sizes:
        t_cover = 0
        b_cover = 0
        t_neg_lb = 0
        t_widths = []
        b_widths = []

        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))

        for _ in range(n_trials):
            sub = rng.choice(x, size=n, replace=True)
            m = np.mean(sub)
            sd = np.std(sub, ddof=1)
            se = sd / np.sqrt(n)

            t_lo, t_hi = m - t_crit * se, m + t_crit * se
            if t_lo <= true_mean <= t_hi:
                t_cover += 1
            if t_lo < 0:
                t_neg_lb += 1
            t_widths.append(t_hi - t_lo)

            # Fast vectorized bootstrap mean
            b_idx = rng.integers(0, n, size=(n_boot_inner, n))
            b_means = sub[b_idx].mean(axis=1)
            b_lo, b_hi = np.percentile(b_means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
            if b_lo <= true_mean <= b_hi:
                b_cover += 1
            b_widths.append(b_hi - b_lo)

        rows.append(
            {
                "Sample Size (n)": n,
                "Textbook t Coverage (%)": round(100 * t_cover / n_trials, 1),
                "Bootstrap Coverage (%)": round(100 * b_cover / n_trials, 1),
                "Textbook Negative Lower Bound (%)": round(100 * t_neg_lb / n_trials, 1),
                "Mean Width: Textbook": round(float(np.mean(t_widths)), 1),
                "Mean Width: Bootstrap": round(float(np.mean(b_widths)), 1),
            }
        )

    return pd.DataFrame(rows)


# =============================================================================
# REGRESSION & PREDICTION INTERVALS (DOMAIN #5)
# =============================================================================
def ols_with_parametric_and_bootstrap_pi(
    t_obs: np.ndarray,
    y_obs: np.ndarray,
    t_grid: np.ndarray,
    model_type: str = "Linear",
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict:
    """
    Fits OLS cumulative trend model (Linear, Log-Linear, or Quadratic) and computes:
      - Textbook Parametric Prediction Interval (analytical t-based PI)
      - Residual Bootstrap Prediction Interval (refit + resampled future error)
    """
    rng = np.random.default_rng(seed)
    n = len(t_obs)

    def _design(t: np.ndarray) -> np.ndarray:
        if model_type == "Quadratic (Poly-2)":
            return np.column_stack([np.ones_like(t), t, t**2])
        return np.column_stack([np.ones_like(t), t])

    y_fit = np.log(np.maximum(y_obs, 1.0)) if model_type == "Log-Linear (Exponential)" else y_obs.copy()
    X = _design(t_obs)
    Xg = _design(t_grid)
    p = X.shape[1]

    # OLS solution via least squares for numerical stability
    beta, _, _, _ = np.linalg.lstsq(X, y_fit, rcond=None)
    y_hat = X @ beta
    resid = y_fit - y_hat

    # Degrees-of-freedom adjusted residual standard error
    dof = max(n - p, 1)
    s2 = float(np.sum(resid**2) / dof)
    s = np.sqrt(s2)

    # Hat-matrix leverage for prediction interval
    XtX_inv = np.linalg.pinv(X.T @ X)
    pred_mean = Xg @ beta
    leverage_grid = np.einsum("ij,jk,ik->i", Xg, XtX_inv, Xg)
    se_pred = s * np.sqrt(1.0 + np.maximum(leverage_grid, 0.0))
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=dof))

    para_lo = pred_mean - t_crit * se_pred
    para_hi = pred_mean + t_crit * se_pred

    # Residual Bootstrap Prediction Interval (centers & scales residuals by sqrt(n/(n-p)))
    adj_resid = (resid - np.mean(resid)) * np.sqrt(n / dof)
    boot_preds = np.empty((n_boot, len(t_grid)), dtype=float)

    for b in range(n_boot):
        r_star = rng.choice(adj_resid, size=n, replace=True)
        y_star = y_hat + r_star
        beta_star, _, _, _ = np.linalg.lstsq(X, y_star, rcond=None)
        # Prediction interval includes both parameter variance AND future error draw
        future_err = rng.choice(adj_resid, size=len(t_grid), replace=True)
        boot_preds[b] = (Xg @ beta_star) + future_err

    boot_lo = np.percentile(boot_preds, 100 * (alpha / 2), axis=0)
    boot_hi = np.percentile(boot_preds, 100 * (1 - alpha / 2), axis=0)

    # Back-transform if Log-Linear
    if model_type == "Log-Linear (Exponential)":
        # Clip log values to avoid overflow in extreme extrapolations
        pred_mean_out = np.exp(np.clip(pred_mean, -10, 22))
        para_lo_out = np.exp(np.clip(para_lo, -10, 22))
        para_hi_out = np.exp(np.clip(para_hi, -10, 22))
        boot_lo_out = np.exp(np.clip(boot_lo, -10, 22))
        boot_hi_out = np.exp(np.clip(boot_hi, -10, 22))
        y_hat_orig = np.exp(np.clip(y_hat, -10, 22))
    else:
        pred_mean_out = pred_mean
        para_lo_out = para_lo
        para_hi_out = para_hi
        boot_lo_out = boot_lo
        boot_hi_out = boot_hi
        y_hat_orig = y_hat

    ss_res = np.sum((y_obs - y_hat_orig) ** 2)
    ss_tot = np.sum((y_obs - np.mean(y_obs)) ** 2)
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    rmse = float(np.sqrt(np.mean((y_obs - y_hat_orig) ** 2)))

    return {
        "beta": beta,
        "r2": r2,
        "rmse": rmse,
        "pred_mean": pred_mean_out,
        "para_lo": para_lo_out,
        "para_hi": para_hi_out,
        "boot_lo": boot_lo_out,
        "boot_hi": boot_hi_out,
    }


def evaluate_overfitting_split(
    t_obs: np.ndarray,
    y_obs: np.ndarray,
    train_frac: float = 0.75,
) -> pd.DataFrame:
    """Time-ordered train/test split to detect polynomial overfitting."""
    n = len(t_obs)
    split_idx = max(int(n * train_frac), 4)
    if split_idx >= n - 1:
        split_idx = n - 2

    t_tr, y_tr = t_obs[:split_idx], y_obs[:split_idx]
    t_te, y_te = t_obs[split_idx:], y_obs[split_idx:]

    # Standardize time on train set for numerical stability in high-degree polynomials
    t_mean, t_std = np.mean(t_tr), max(np.std(t_tr), 1e-6)
    z_tr = (t_tr - t_mean) / t_std
    z_te = (t_te - t_mean) / t_std

    results = []
    for name, deg, is_log in [
        ("Linear (Deg 1)", 1, False),
        ("Log-Linear (Exp)", 1, True),
        ("Quadratic (Deg 2)", 2, False),
        ("Cubic (Deg 3)", 3, False),
        ("Quartic (Deg 4)", 4, False),
    ]:
        X_tr = np.column_stack([z_tr**k for k in range(deg + 1)])
        X_te = np.column_stack([z_te**k for k in range(deg + 1)])
        target = np.log(np.maximum(y_tr, 1.0)) if is_log else y_tr

        beta, _, _, _ = np.linalg.lstsq(X_tr, target, rcond=None)
        p_tr = np.exp(np.clip(X_tr @ beta, -10, 22)) if is_log else (X_tr @ beta)
        p_te = np.exp(np.clip(X_te @ beta, -10, 22)) if is_log else (X_te @ beta)

        rmse_tr = float(np.sqrt(np.mean((y_tr - p_tr) ** 2)))
        rmse_te = float(np.sqrt(np.mean((y_te - p_te) ** 2)))
        ratio = rmse_te / max(rmse_tr, 1.0)

        results.append(
            {
                "Model": name,
                "Train RMSE": round(rmse_tr, 1),
                "Test RMSE (Out-of-Sample)": round(rmse_te, 1),
                "Generalization Ratio (Test/Train)": round(ratio, 2),
                "Status": "Overfitting Risk" if ratio > 2.5 else "Reasonable",
            }
        )
    return pd.DataFrame(results)


# =============================================================================
# 2027-2030 COMPOUND POISSON-BOOTSTRAP MONTE CARLO SIMULATOR
# =============================================================================
def simulate_2027_2030_trajectories(
    jobs_array: np.ndarray,
    first_date: pd.Timestamp,
    last_date: pd.Timestamp,
    baseline_total: float,
    n_events_total: int,
    n_sims: int = 3000,
    annual_rate_growth: float = 0.15,
    underreporting_multiplier: float = 1.0,
    seed: int = 2027,
) -> tuple[pd.DataFrame, dict[int, np.ndarray]]:
    """
    Simulates monthly cumulative white-collar AI job losses from `last_date`
    through December 2030 using a Compound Poisson-Bootstrap process:
      1. Monthly event rate lambda_b ~ Gamma(shape=N_obs, scale=1/T_obs_months)
         capturing Poisson rate estimation uncertainty.
      2. Rate evolves annually by (1 + annual_rate_growth)^years_ahead.
      3. Each simulated event draws its size empirically with replacement from
         observed white-collar `jobs_affected` * underreporting_multiplier.
    """
    rng = np.random.default_rng(seed)

    obs_months = max((last_date - first_date).days / 30.4375, 1.0)
    # Monthly steps from next month after last_date through Dec 2030
    start_month = (last_date + pd.offsets.MonthEnd(1)).normalize()
    future_dates = pd.date_range(start=start_month, end="2030-12-31", freq="ME")

    if len(future_dates) == 0:
        future_dates = pd.date_range(start="2027-01-31", end="2030-12-31", freq="ME")

    n_months = len(future_dates)
    years_ahead = np.array([(d - last_date).days / 365.25 for d in future_dates])

    # Parameter uncertainty on monthly arrival rate (conjugate Gamma posterior)
    lambda_draws = rng.gamma(shape=max(n_events_total, 1), scale=1.0 / obs_months, size=n_sims)

    # Monthly expected rates matrix: (n_sims, n_months)
    growth_curve = (1.0 + annual_rate_growth) ** years_ahead
    rate_matrix = np.outer(lambda_draws, growth_curve)

    # Draw event counts per sim per month
    event_counts = rng.poisson(lam=np.clip(rate_matrix, 0.0, 500.0))

    # Draw event magnitudes via empirical bootstrap
    scaled_sizes = jobs_array * underreporting_multiplier
    monthly_losses = np.zeros((n_sims, n_months), dtype=float)

    for m in range(n_months):
        counts_m = event_counts[:, m]
        total_events_m = int(counts_m.sum())
        if total_events_m > 0:
            sampled_sizes = rng.choice(scaled_sizes, size=total_events_m, replace=True)
            # Group-sum sampled sizes per simulation using cumulative indices
            ends = np.cumsum(counts_m)
            starts = ends - counts_m
            cs = np.concatenate(([0.0], np.cumsum(sampled_sizes)))
            monthly_losses[:, m] = cs[ends] - cs[starts]

    cum_paths = baseline_total * underreporting_multiplier + np.cumsum(monthly_losses, axis=1)

    summary_df = pd.DataFrame(
        {
            "date": future_dates,
            "P5": np.percentile(cum_paths, 5, axis=0),
            "P25": np.percentile(cum_paths, 25, axis=0),
            "Median": np.percentile(cum_paths, 50, axis=0),
            "Mean": np.mean(cum_paths, axis=0),
            "P75": np.percentile(cum_paths, 75, axis=0),
            "P95": np.percentile(cum_paths, 95, axis=0),
        }
    )

    # Capture end-of-year distributions for 2027, 2028, 2029, 2030
    year_end_dists = {}
    for yr in [2027, 2028, 2029, 2030]:
        yr_indices = np.where(future_dates.year == yr)[0]
        if len(yr_indices) > 0:
            year_end_dists[yr] = cum_paths[:, yr_indices[-1]]

    return summary_df, year_end_dists


# =============================================================================
# SIDEBAR & GLOBAL CONTROLS
# =============================================================================
df_raw, detected_cols = load_ai_layoffs()

st.title("White-Collar Jobs AI Is Predicted to Kill")
st.caption(
    "Hybrid Project #5 (Regression with Prediction Intervals) + #8 (Bootstrap vs. Textbook CIs) "
    "| Data Source: Hugging Face `aiimpacted/ai-job-losses`"
)

with st.sidebar:
    st.header("1. White-Collar Cohort Filter")
    all_industries = sorted(df_raw["industry"].unique().tolist())
    default_wc = [ind for ind in all_industries if is_white_collar_industry(ind)]
    if not default_wc:
        default_wc = all_industries

    selected_industries = st.multiselect(
        "Included White-Collar Industries",
        options=all_industries,
        default=default_wc,
        help="Pre-selected using white-collar industry keywords. Adjust to test sensitivity.",
    )

    exclude_top_k = st.slider(
        "Sensitivity Check: Exclude Top-K Mega-Outliers",
        min_value=0,
        max_value=5,
        value=0,
        help="Remove the K largest layoff events (e.g., Oracle/Citigroup) to see how outliers distort parametric vs. bootstrap intervals.",
    )

    st.divider()
    st.header("2. Inference & Simulation Settings")
    conf_level = st.selectbox("Confidence / Prediction Level", [0.90, 0.95, 0.99], index=1)
    alpha = 1.0 - conf_level
    n_boot = st.slider("Bootstrap Resamples (B)", 1000, 10000, 5000, step=1000)

    st.divider()
    st.header("3. 2027–2030 Scenario Controls")
    n_sims = st.slider("Monte Carlo Trajectories", 1000, 5000, 2500, step=500)
    annual_growth = st.slider(
        "Annual AI Layoff Event Acceleration (%)",
        min_value=-20,
        max_value=100,
        value=20,
        step=5,
        help="Annual % growth in monthly layoff announcement frequency from 2027 to 2030.",
    ) / 100.0
    underreport_mult = st.slider(
        "Undisclosed / Underreporting Multiplier",
        min_value=1.0,
        max_value=10.0,
        value=1.0,
        step=0.5,
        help="1.0x = strictly employer-admitted floor. Higher values model silent AI attrition & hiring freezes.",
    )

# Apply filters
df_wc_all = df_raw[df_raw["industry"].isin(selected_industries)].copy()
df_wc_disclosed = df_wc_all.dropna(subset=["jobs_affected"]).copy()
df_wc_disclosed = df_wc_disclosed[df_wc_disclosed["jobs_affected"] > 0].copy()

if exclude_top_k > 0 and len(df_wc_disclosed) > exclude_top_k + 5:
    top_idx = df_wc_disclosed.nlargest(exclude_top_k, "jobs_affected").index
    df_wc_disclosed = df_wc_disclosed.drop(index=top_idx)

if len(df_wc_disclosed) < 5:
    st.warning("Fewer than 5 disclosed layoff events match your filter. Select more industries in the sidebar.")
    st.stop()

jobs = df_wc_disclosed["jobs_affected"].to_numpy(dtype=float)

# Time-series dataset (only rows with valid date + disclosed jobs)
df_ts = (
    df_wc_disclosed.dropna(subset=["date"])
    .sort_values("date")
    .reset_index(drop=True)
)
df_ts["cum_jobs"] = df_ts["jobs_affected"].cumsum()
first_date = df_ts["date"].min()
last_date = df_ts["date"].max()
df_ts["days_since_start"] = (df_ts["date"] - first_date).dt.days.astype(float)

# Pre-compute core statistics shared across tabs
t_mean, t_lo, t_hi = textbook_t_ci(jobs, alpha=alpha)
boot_mean_res = bootstrap_ci(jobs, np.mean, n_boot=n_boot, alpha=alpha, seed=42)
boot_med_res = bootstrap_ci(jobs, np.median, n_boot=n_boot, alpha=alpha, seed=43)
boot_trim_res = bootstrap_ci(
    jobs, lambda arr: stats.trim_mean(arr, 0.10), n_boot=n_boot, alpha=alpha, seed=44
)
shapiro_stat, shapiro_p = stats.shapiro(jobs) if len(jobs) <= 5000 else (np.nan, np.nan)
skew_val = float(stats.skew(jobs))
kurt_val = float(stats.kurtosis(jobs))

# Pre-compute 2027-2030 Monte Carlo trajectories
sim_summary, year_end_dists = simulate_2027_2030_trajectories(
    jobs_array=jobs,
    first_date=first_date,
    last_date=last_date,
    baseline_total=float(df_ts["cum_jobs"].iloc[-1]),
    n_events_total=len(df_ts),
    n_sims=n_sims,
    annual_rate_growth=annual_growth,
    underreporting_multiplier=underreport_mult,
    seed=2027,
)


# =============================================================================
# TABS
# =============================================================================
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. White-Collar Data & Skewness",
        "2. Bootstrap vs. Textbook CIs (#8)",
        "3. Trend Regression & 2027–2030 Sim (#5)",
        "4. AI vs. You Claim Checker",
    ]
)


# -----------------------------------------------------------------------------
# TAB 1: DATA DIAGNOSTICS
# -----------------------------------------------------------------------------
with tab1:
    st.subheader("Verified White-Collar AI Layoff Disclosures")
    n_total_wc = len(df_wc_all)
    n_disclosed = len(df_wc_disclosed)
    n_undisclosed = n_total_wc - n_disclosed

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("White-Collar Events", f"{n_total_wc}", f"{n_undisclosed} undisclosed headcount")
    c2.metric("Disclosed Jobs Cut (Floor)", f"{int(jobs.sum()):,}")
    c3.metric("Mean vs. Median", f"{np.mean(jobs):,.0f}", f"Median: {np.median(jobs):,.0f}")
    c4.metric("Skewness", f"{skew_val:.2f}", "Heavy right tail" if skew_val > 1 else "Moderate")
    c5.metric(
        "Shapiro-Wilk p-value",
        f"{shapiro_p:.2e}" if pd.notna(shapiro_p) else "N/A",
        "Rejects Normality" if pd.notna(shapiro_p) and shapiro_p < 0.05 else "Normal-like",
    )

    col_left, col_right = st.columns(2)
    with col_left:
        fig_hist = px.histogram(
            df_wc_disclosed,
            x="jobs_affected",
            color="industry",
            nbins=25,
            marginal="box",
            title="Distribution of Disclosed White-Collar Layoff Sizes",
            labels={"jobs_affected": "Jobs Affected per Event"},
        )
        fig_hist.add_vline(x=np.mean(jobs), line_dash="dash", line_color="red", annotation_text="Mean")
        fig_hist.add_vline(x=np.median(jobs), line_dash="dot", line_color="green", annotation_text="Median")
        st.plotly_chart(fig_hist, use_container_width=True)

    with col_right:
        # Normal Q-Q Plot to show heavy tail deviation
        (osm, osr), (slope, intercept, _) = stats.probplot(jobs, dist="norm")
        fig_qq = go.Figure()
        fig_qq.add_trace(go.Scatter(x=osm, y=osr, mode="markers", name="Observed Layoffs"))
        fig_qq.add_trace(
            go.Scatter(
                x=osm,
                y=slope * osm + intercept,
                mode="lines",
                name="Normal Reference Line",
                line=dict(color="red", dash="dash"),
            )
        )
        fig_qq.update_layout(
            title="Normal Q-Q Plot (Extreme Upper-Tail Departure)",
            xaxis_title="Theoretical Normal Quantiles",
            yaxis_title="Observed Jobs Affected",
        )
        st.plotly_chart(fig_qq, use_container_width=True)

    st.markdown("**Industry Breakdown (Disclosed Headcounts)**")
    ind_summary = (
        df_wc_disclosed.groupby("industry", as_index=False)
        .agg(
            Events=("jobs_affected", "count"),
            Total_Jobs=("jobs_affected", "sum"),
            Mean_Jobs=("jobs_affected", "mean"),
            Median_Jobs=("jobs_affected", "median"),
            Max_Event=("jobs_affected", "max"),
        )
        .sort_values("Total_Jobs", ascending=False)
    )
    st.dataframe(ind_summary, use_container_width=True, hide_index=True)

    with st.expander("Inspect Filtered Corporate Quotes & Event Records"):
        display_cols = ["date", "company", "industry", "country", "jobs_affected", "quote", "quote_by"]
        st.dataframe(
            df_wc_all[display_cols].sort_values("jobs_affected", ascending=False),
            use_container_width=True,
            hide_index=True,
        )


# -----------------------------------------------------------------------------
# TAB 2: DOMAIN #8 — BOOTSTRAP VS TEXTBOOK CIs
# -----------------------------------------------------------------------------
with tab2:
    st.subheader(f"Textbook Parametric t-Interval vs. Bootstrap ({int(conf_level*100)}% CI)")
    st.markdown(
        "Standard textbook formulas assume a symmetric, approximately normal sampling distribution. "
        "With heavy-tailed layoff counts (e.g., 20–50 person cuts alongside 20,000-person shocks), "
        "symmetric **t-intervals** can underestimate upper risk or even produce **negative lower bounds**."
    )

    ci_table = pd.DataFrame(
        [
            {
                "Estimator": "Mean (Textbook t-CI)",
                "Point Estimate": round(t_mean, 1),
                "Lower Bound": round(t_lo, 1),
                "Upper Bound": round(t_hi, 1),
                "Width": round(t_hi - t_lo, 1),
                "Asymmetry Ratio (Right/Left)": round((t_hi - t_mean) / max(t_mean - t_lo, 1e-6), 2),
                "Diagnostic Note": "IMPOSSIBLE NEGATIVE LOWER BOUND!" if t_lo < 0 else "Forces symmetry",
            },
            {
                "Estimator": "Mean (Bootstrap Percentile)",
                "Point Estimate": round(boot_mean_res["observed"], 1),
                "Lower Bound": round(boot_mean_res["pct_low"], 1),
                "Upper Bound": round(boot_mean_res["pct_high"], 1),
                "Width": round(boot_mean_res["pct_high"] - boot_mean_res["pct_low"], 1),
                "Asymmetry Ratio (Right/Left)": round(
                    (boot_mean_res["pct_high"] - boot_mean_res["observed"])
                    / max(boot_mean_res["observed"] - boot_mean_res["pct_low"], 1e-6),
                    2,
                ),
                "Diagnostic Note": f"Captures skew (boot skew={boot_mean_res['boot_skew']:.2f})",
            },
            {
                "Estimator": "Mean (Bootstrap BCa)",
                "Point Estimate": round(boot_mean_res["observed"], 1),
                "Lower Bound": round(boot_mean_res["bca_low"], 1),
                "Upper Bound": round(boot_mean_res["bca_high"], 1),
                "Width": round(boot_mean_res["bca_high"] - boot_mean_res["bca_low"], 1),
                "Asymmetry Ratio (Right/Left)": round(
                    (boot_mean_res["bca_high"] - boot_mean_res["observed"])
                    / max(boot_mean_res["observed"] - boot_mean_res["bca_low"], 1e-6),
                    2,
                ),
                "Diagnostic Note": "Bias & acceleration adjusted (gold standard)",
            },
            {
                "Estimator": "Median (Bootstrap BCa)",
                "Point Estimate": round(boot_med_res["observed"], 1),
                "Lower Bound": round(boot_med_res["bca_low"], 1),
                "Upper Bound": round(boot_med_res["bca_high"], 1),
                "Width": round(boot_med_res["bca_high"] - boot_med_res["bca_low"], 1),
                "Asymmetry Ratio (Right/Left)": round(
                    (boot_med_res["bca_high"] - boot_med_res["observed"])
                    / max(boot_med_res["observed"] - boot_med_res["bca_low"], 1e-6),
                    2,
                ),
                "Diagnostic Note": "Robust to mega-layoff outliers",
            },
            {
                "Estimator": "10% Trimmed Mean (Bootstrap BCa)",
                "Point Estimate": round(boot_trim_res["observed"], 1),
                "Lower Bound": round(boot_trim_res["bca_low"], 1),
                "Upper Bound": round(boot_trim_res["bca_high"], 1),
                "Width": round(boot_trim_res["bca_high"] - boot_trim_res["bca_low"], 1),
                "Asymmetry Ratio (Right/Left)": round(
                    (boot_trim_res["bca_high"] - boot_trim_res["observed"])
                    / max(boot_trim_res["observed"] - boot_trim_res["bca_low"], 1e-6),
                    2,
                ),
                "Diagnostic Note": "Balances tail sensitivity & mean",
            },
        ]
    )
    st.dataframe(ci_table, use_container_width=True, hide_index=True)

    # Visual comparison of Bootstrap sampling distribution vs Textbook Normal/t curve
    fig_boot = go.Figure()
    fig_boot.add_trace(
        go.Histogram(
            x=boot_mean_res["boot_stats"],
            nbinsx=60,
            histnorm="probability density",
            name="Bootstrap Sampling Dist. of Mean",
            opacity=0.65,
        )
    )
    x_norm = np.linspace(
        min(t_lo, boot_mean_res["boot_stats"].min()),
        max(t_hi, boot_mean_res["boot_stats"].max()),
        300,
    )
    se_obs = np.std(jobs, ddof=1) / np.sqrt(len(jobs))
    y_t = stats.t.pdf((x_norm - t_mean) / se_obs, df=len(jobs) - 1) / se_obs
    fig_boot.add_trace(
        go.Scatter(
            x=x_norm,
            y=y_t,
            mode="lines",
            name="Textbook t-Distribution Assumption",
            line=dict(color="red", width=2.5),
        )
    )

    for val, lbl, col, dash in [
        (t_lo, "Textbook Low", "red", "dash"),
        (t_hi, "Textbook High", "red", "dash"),
        (boot_mean_res["bca_low"], "BCa Low", "green", "solid"),
        (boot_mean_res["bca_high"], "BCa High", "green", "solid"),
    ]:
        fig_boot.add_vline(x=val, line_color=col, line_dash=dash, annotation_text=lbl)

    fig_boot.update_layout(
        title=f"Sampling Distribution of the Mean (n={len(jobs)}, B={n_boot:,}): Where Textbook & Bootstrap Disagree",
        xaxis_title="Resampled Mean Jobs per White-Collar Event",
        yaxis_title="Density",
    )
    st.plotly_chart(fig_boot, use_container_width=True)

    st.divider()
    st.subheader("When Do CIs Disagree? Subsample Coverage Simulation")
    st.caption(
        "Simulates repeated samples of size n from the empirical white-collar distribution to test "
        "actual coverage vs. the nominal target and measure how often textbook t-CIs drop below zero."
    )
    if st.button("Run Subsample Disagreement Simulation", type="primary"):
        n_sizes = sorted(list({10, 15, 25, 35, len(jobs)}))
        with st.spinner("Running Monte Carlo CI coverage study..."):
            study_df = run_subsample_disagreement_study(
                jobs, sample_sizes=n_sizes, n_trials=250, n_boot_inner=400, alpha=alpha
            )
        st.dataframe(study_df, use_container_width=True, hide_index=True)

        fig_cov = go.Figure()
        fig_cov.add_trace(
            go.Scatter(
                x=study_df["Sample Size (n)"],
                y=study_df["Textbook t Coverage (%)"],
                mode="lines+markers",
                name="Textbook t-CI Coverage (%)",
            )
        )
        fig_cov.add_trace(
            go.Scatter(
                x=study_df["Sample Size (n)"],
                y=study_df["Bootstrap Coverage (%)"],
                mode="lines+markers",
                name="Bootstrap Percentile Coverage (%)",
            )
        )
        fig_cov.add_hline(
            y=conf_level * 100,
            line_dash="dot",
            line_color="gray",
            annotation_text=f"Nominal {int(conf_level*100)}% Target",
        )
        fig_cov.update_layout(
            title="Actual Empirical Coverage Rate by Sample Size (n)",
            xaxis_title="Sample Size (n)",
            yaxis_title="Coverage (%)",
        )
        st.plotly_chart(fig_cov, use_container_width=True)


# -----------------------------------------------------------------------------
# TAB 3: DOMAIN #5 — REGRESSION WITH PREDICTION INTERVALS + 2027-2030 SIM
# -----------------------------------------------------------------------------
with tab3:
    st.subheader("Part A: Cumulative Trend Regression — Parametric vs. Bootstrap Prediction Intervals")
    reg_model = st.radio(
        "Cumulative Trend Specification",
        ["Linear", "Log-Linear (Exponential)", "Quadratic (Poly-2)"],
        horizontal=True,
    )

    t_obs = df_ts["days_since_start"].to_numpy()
    y_obs = df_ts["cum_jobs"].to_numpy()

    # Build grid through end of 2028 for regression extrapolation comparison
    reg_end_date = pd.Timestamp("2028-12-31")
    grid_dates = pd.date_range(start=first_date, end=reg_end_date, freq="15D")
    t_grid = (grid_dates - first_date).days.to_numpy(dtype=float)

    reg_res = ols_with_parametric_and_bootstrap_pi(
        t_obs=t_obs,
        y_obs=y_obs,
        t_grid=t_grid,
        model_type=reg_model,
        n_boot=min(n_boot, 2000),
        alpha=alpha,
        seed=99,
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("In-Sample R²", f"{reg_res['r2']:.3f}")
    m2.metric("In-Sample RMSE", f"{reg_res['rmse']:,.0f} jobs")
    m3.metric(
        "Dec 2028 Point Forecast",
        f"{reg_res['pred_mean'][-1]:,.0f} jobs",
        f"Boot PI: [{max(0, reg_res['boot_lo'][-1]):,.0f}, {reg_res['boot_hi'][-1]:,.0f}]",
    )

    fig_reg = go.Figure()
    # Parametric PI band
    fig_reg.add_trace(
        go.Scatter(
            x=np.concatenate([grid_dates, grid_dates[::-1]]),
            y=np.concatenate([reg_res["para_hi"], np.maximum(0, reg_res["para_lo"])[::-1]]),
            fill="toself",
            fillcolor="rgba(239, 85, 59, 0.16)",
            line=dict(color="rgba(255,255,255,0)"),
            name=f"Textbook Parametric {int(conf_level*100)}% PI",
        )
    )
    # Bootstrap PI band
    fig_reg.add_trace(
        go.Scatter(
            x=np.concatenate([grid_dates, grid_dates[::-1]]),
            y=np.concatenate([reg_res["boot_hi"], np.maximum(0, reg_res["boot_lo"])[::-1]]),
            fill="toself",
            fillcolor="rgba(0, 204, 150, 0.20)",
            line=dict(color="rgba(255,255,255,0)"),
            name=f"Residual Bootstrap {int(conf_level*100)}% PI",
        )
    )
    fig_reg.add_trace(
        go.Scatter(
            x=grid_dates,
            y=reg_res["pred_mean"],
            mode="lines",
            name=f"{reg_model} Trend Fit",
            line=dict(color="royalblue", width=2.5),
        )
    )
    fig_reg.add_trace(
        go.Scatter(
            x=df_ts["date"],
            y=df_ts["cum_jobs"],
            mode="markers",
            name="Observed Cumulative Disclosures",
            marker=dict(color="black", size=7),
            text=df_ts["company"],
            hovertemplate="<b>%{text}</b><br>Date: %{x|%Y-%m-%d}<br>Cumulative Jobs: %{y:,.0f}<extra></extra>",
        )
    )
    fig_reg.update_layout(
        title=f"Cumulative White-Collar AI Layoffs: {reg_model} Regression & Prediction Intervals",
        xaxis_title="Date",
        yaxis_title="Cumulative Jobs Disclosed",
    )
    st.plotly_chart(fig_reg, use_container_width=True)

    st.divider()
    st.subheader("Part B: 2027–2030 Compound Poisson–Bootstrap Monte Carlo Forecast")
    st.markdown(
        f"Simulates **{n_sims:,} future trajectories** through December 2030 by drawing uncertain monthly "
        f"arrival rates (Gamma posterior from {len(df_ts)} observed events), growing at **{annual_growth*100:+.0f}%/yr**, "
        f"and empirically bootstrapping layoff sizes from observed white-collar events "
        f"(scaled by **{underreport_mult:.1f}x** underreporting multiplier)."
    )

    fig_sim = go.Figure()
    # Observed historical trajectory (scaled by underreporting multiplier for continuity)
    fig_sim.add_trace(
        go.Scatter(
            x=df_ts["date"],
            y=df_ts["cum_jobs"] * underreport_mult,
            mode="lines+markers",
            name="Observed Cumulative Path",
            line=dict(color="black", width=2.5),
        )
    )
    # 90% fan (P5 to P95)
    fig_sim.add_trace(
        go.Scatter(
            x=pd.concat([sim_summary["date"], sim_summary["date"].iloc[::-1]]),
            y=pd.concat([sim_summary["P95"], sim_summary["P5"].iloc[::-1]]),
            fill="toself",
            fillcolor="rgba(99, 110, 250, 0.16)",
            line=dict(color="rgba(255,255,255,0)"),
            name="90% Simulation Interval (P5–P95)",
        )
    )
    # 50% fan (P25 to P75)
    fig_sim.add_trace(
        go.Scatter(
            x=pd.concat([sim_summary["date"], sim_summary["date"].iloc[::-1]]),
            y=pd.concat([sim_summary["P75"], sim_summary["P25"].iloc[::-1]]),
            fill="toself",
            fillcolor="rgba(99, 110, 250, 0.32)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Interquartile Range (P25–P75)",
        )
    )
    fig_sim.add_trace(
        go.Scatter(
            x=sim_summary["date"],
            y=sim_summary["Median"],
            mode="lines",
            name="Simulated Median",
            line=dict(color="royalblue", width=2.5),
        )
    )
    fig_sim.add_trace(
        go.Scatter(
            x=sim_summary["date"],
            y=sim_summary["Mean"],
            mode="lines",
            name="Simulated Mean (Skew-Pulled)",
            line=dict(color="darkorange", dash="dash", width=2),
        )
    )
    fig_sim.update_layout(
        title="Simulated Cumulative White-Collar AI Job Losses (2027–2030)",
        xaxis_title="Year",
        yaxis_title="Projected Cumulative White-Collar Jobs Cut",
    )
    st.plotly_chart(fig_sim, use_container_width=True)

    # Yearly Summary Table
    yr_rows = []
    for yr, arr in year_end_dists.items():
        yr_rows.append(
            {
                "Year-End": str(yr),
                "P5 (Low)": f"{np.percentile(arr, 5):,.0f}",
                "P25": f"{np.percentile(arr, 25):,.0f}",
                "Median (P50)": f"{np.percentile(arr, 50):,.0f}",
                "Mean": f"{np.mean(arr):,.0f}",
                "P75": f"{np.percentile(arr, 75):,.0f}",
                "P95 (High Risk)": f"{np.percentile(arr, 95):,.0f}",
            }
        )
    st.dataframe(pd.DataFrame(yr_rows), use_container_width=True, hide_index=True)


# -----------------------------------------------------------------------------
# TAB 4: AI VS YOU CLAIM CHECKER & AUDIT REPORT
# -----------------------------------------------------------------------------
with tab4:
    st.subheader("AI vs. You: Audit an LLM's Statistical Claims & Forecast")
    st.markdown(
        "Enter the claims an AI model gave you (about the average layoff CI, normality, and a 2027–2030 forecast). "
        "This audit tests those claims directly against your BCa Bootstrap, Monte Carlo simulation, and out-of-sample overfitting check."
    )

    preset = st.selectbox(
        "Load a Preset Scenario (or customize below)",
        [
            "Custom Input",
            "Preset A: Naive Textbook AI (uses symmetric t-CI & claims CLT holds)",
            "Preset B: Headline Hype Forecast (predicts 10,000,000 white-collar jobs cut by 2030)",
            "Preset C: Conservative Extrapolator (predicts 250,000 disclosed jobs by 2029)",
        ],
    )

    # Set defaults from preset
    def_mean_lo = max(0.0, round(t_lo, 0))
    def_mean_hi = round(t_hi, 0)
    def_clt_claim = True
    def_target_yr = 2030
    def_forecast = 500_000

    if preset.startswith("Preset A"):
        def_mean_lo, def_mean_hi = round(t_lo, 0), round(t_hi, 0)
        def_clt_claim = True
        def_target_yr = 2028
        def_forecast = int(np.median(year_end_dists.get(2028, np.array([200_000]))))
    elif preset.startswith("Preset B"):
        def_mean_lo, def_mean_hi = 1500.0, 4500.0
        def_clt_claim = False
        def_target_yr = 2030
        def_forecast = 10_000_000
    elif preset.startswith("Preset C"):
        def_mean_lo, def_mean_hi = round(boot_mean_res["bca_low"], 0), round(boot_mean_res["bca_high"], 0)
        def_clt_claim = False
        def_target_yr = 2029
        def_forecast = 250_000

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**1. AI's Inference Claim (Domain #8)**")
        ai_ci_lo = st.number_input("AI's Claimed 95% CI Lower Bound (jobs/event)", value=float(def_mean_lo), step=100.0)
        ai_ci_hi = st.number_input("AI's Claimed 95% CI Upper Bound (jobs/event)", value=float(def_mean_hi), step=100.0)
        ai_claims_normal = st.checkbox(
            "AI claimed: 'n is large enough for CLT / standard textbook t-interval is valid'",
            value=def_clt_claim,
        )

    with col_b:
        st.markdown("**2. AI's Forecast Claim (Domain #5)**")
        ai_target_year = st.selectbox("Target Year of AI Forecast", [2027, 2028, 2029, 2030], index=[2027, 2028, 2029, 2030].index(def_target_yr))
        ai_forecast_val = st.number_input(
            "AI's Predicted Cumulative White-Collar Jobs Cut",
            min_value=1_000,
            max_value=500_000_000,
            value=int(def_forecast),
            step=10_000,
        )

    # --- Audit Calculations ---
    st.divider()
    st.markdown("### Audit Verdict")

    # Test 1: Mean CI Discrepancy
    bca_lo, bca_hi = boot_mean_res["bca_low"], boot_mean_res["bca_high"]
    lo_err = abs(ai_ci_lo - bca_lo) / max(bca_lo, 1.0)
    hi_err = abs(ai_ci_hi - bca_hi) / max(bca_hi, 1.0)

    v1, v2, v3 = st.columns(3)

    # Verdict 1: Normality / CLT check
    normality_fails = (pd.notna(shapiro_p) and shapiro_p < 0.05) and (abs(boot_mean_res["boot_skew"]) > 0.5 or t_lo < 0)
    if ai_claims_normal and normality_fails:
        v1.error(
            f"**CLT / Normality Claim: DISPROVEN**\n\n"
            f"Shapiro-Wilk p = `{shapiro_p:.2e}`, sample skewness = `{skew_val:.2f}`, and even the "
            f"bootstrap sampling distribution of the mean remains right-skewed (`{boot_mean_res['boot_skew']:.2f}`)."
        )
    elif ai_claims_normal:
        v1.warning(
            f"**CLT / Normality Claim: CAUTION**\n\n"
            f"Raw data skewness is `{skew_val:.2f}` (Shapiro p = `{shapiro_p:.2e}`). Check BCa vs. t-interval asymmetry."
        )
    else:
        v1.success(
            f"**Normality Awareness: PASSED**\n\n"
            f"Correctly avoids relying blindly on normal/t assumptions (skewness = `{skew_val:.2f}`)."
        )

    # Verdict 2: Mean CI accuracy vs BCa Bootstrap
    if ai_ci_lo < 0:
        v2.error(
            f"**CI Audit: INVALID BOUND**\n\n"
            f"AI lower bound (`{ai_ci_lo:,.0f}`) is negative—physically impossible for layoff counts. "
            f"BCa Bootstrap gives `[{bca_lo:,.0f}, {bca_hi:,.0f}]`."
        )
    elif lo_err > 0.25 or hi_err > 0.25:
        v2.warning(
            f"**CI Audit: SIGNIFICANT DISAGREEMENT**\n\n"
            f"AI CI `[{ai_ci_lo:,.0f}, {ai_ci_hi:,.0f}]` diverges >25% from BCa Bootstrap `[{bca_lo:,.0f}, {bca_hi:,.0f}]`."
        )
    else:
        v2.success(
            f"**CI Audit: CONSISTENT**\n\n"
            f"AI CI aligns reasonably with BCa Bootstrap `[{bca_lo:,.0f}, {bca_hi:,.0f}]`."
        )

    # Verdict 3: Forecast plausibility against 2027-2030 Monte Carlo distribution
    target_dist = year_end_dists[ai_target_year]
    emp_percentile = float(np.mean(target_dist <= ai_forecast_val) * 100)
    sim_p5, sim_p50, sim_p95 = np.percentile(target_dist, [5, 50, 95])

    if ai_forecast_val > sim_p95:
        ratio_to_med = ai_forecast_val / max(sim_p50, 1.0)
        v3.error(
            f"**{ai_target_year} Forecast: ABOVE 95th PERCENTILE**\n\n"
            f"AI predicts `{ai_forecast_val:,.0f}` ({ratio_to_med:.1f}x simulated median `{sim_p50:,.0f}`). "
            f"Lies at the **{emp_percentile:.1f}th percentile** of verified-rate simulations "
            f"(requires much steeper acceleration or unrecorded silent attrition)."
        )
    elif ai_forecast_val < sim_p5:
        v3.warning(
            f"**{ai_target_year} Forecast: BELOW 5th PERCENTILE**\n\n"
            f"AI predicts `{ai_forecast_val:,.0f}` ({emp_percentile:.1f}th percentile), below the P5 floor (`{sim_p5:,.0f}`)."
        )
    else:
        v3.success(
            f"**{ai_target_year} Forecast: INSIDE 90% SIM BAND**\n\n"
            f"AI predicts `{ai_forecast_val:,.0f}` ({emp_percentile:.1f}th percentile). "
            f"Consistent with P5–P95 range `[{sim_p5:,.0f}, {sim_p95:,.0f}]`."
        )

    # Histogram of target year simulated distribution with AI claim pin
    fig_audit = go.Figure()
    fig_audit.add_trace(
        go.Histogram(
            x=target_dist,
            nbinsx=55,
            name=f"Simulated {ai_target_year} Cumulative Layoffs",
            opacity=0.72,
        )
    )
    fig_audit.add_vline(x=sim_p5, line_dash="dot", line_color="gray", annotation_text="P5")
    fig_audit.add_vline(x=sim_p50, line_dash="dash", line_color="blue", annotation_text="Median")
    fig_audit.add_vline(x=sim_p95, line_dash="dot", line_color="gray", annotation_text="P95")

    # Only draw AI claim vertical line inside plot if within 3x of max to avoid squishing the histogram
    if ai_forecast_val <= target_dist.max() * 3.0:
        fig_audit.add_vline(
            x=ai_forecast_val,
            line_color="crimson",
            line_width=3,
            annotation_text=f"AI Claim: {ai_forecast_val:,.0f}",
        )
    else:
        st.info(
            f"Note: The AI claim ({ai_forecast_val:,.0f}) is more than 3x larger than the highest simulated "
            f"trajectory ({target_dist.max():,.0f}), so the vertical marker is off-scale to the right."
        )

    fig_audit.update_layout(
        title=f"Where Does the AI's {ai_target_year} Prediction Sit in Our {n_sims:,}-Run Simulation?",
        xaxis_title=f"Cumulative White-Collar Jobs Cut by End of {ai_target_year}",
        yaxis_title="Simulation Count",
    )
    st.plotly_chart(fig_audit, use_container_width=True)

    # Overfitting Audit (Domain #5 requirement: check AI's model for overfitting)
    st.divider()
    st.markdown("### Overfitting Audit: Time-Ordered Train (75%) vs. Test (25%) Split")
    st.caption(
        "LLMs frequently fit higher-degree polynomials to cumulative time series to boost in-sample R². "
        "Below we compare in-sample vs. out-of-sample RMSE on the final 25% of chronological layoff events."
    )
    overfit_df = evaluate_overfitting_split(t_obs, y_obs, train_frac=0.75)
    st.dataframe(overfit_df, use_container_width=True, hide_index=True)

    # Exportable Markdown Summary Report for Assignment Submission
    report_md = f"""# Statistical Verification Report: White-Collar AI Job Losses
Generated: {dt.datetime.now().strftime('%Y-%m-%d %H:%M')}
Dataset: `aiimpacted/ai-job-losses` (Filtered White-Collar Industries: {', '.join(selected_industries)})

## 1. Sample & Distribution Diagnostics
- Total White-Collar Events: {len(df_wc_all)} ({len(df_wc_disclosed)} disclosed headcounts; {len(df_wc_all) - len(df_wc_disclosed)} undisclosed)
- Total Disclosed Jobs (Verified Floor): {int(jobs.sum()):,}
- Mean: {np.mean(jobs):,.1f} | Median: {np.median(jobs):,.1f} | Skewness: {skew_val:.2f} | Excess Kurtosis: {kurt_val:.2f}
- Shapiro-Wilk Normality Test: W = {shapiro_stat:.4f}, p = {shapiro_p:.2e}

## 2. Textbook t-CI vs. Bootstrap ({int(conf_level*100)}% CI, B={n_boot:,})
- Textbook Parametric t-CI (Mean): [{t_lo:,.1f}, {t_hi:,.1f}]
- Bootstrap Percentile CI (Mean): [{boot_mean_res['pct_low']:,.1f}, {boot_mean_res['pct_high']:,.1f}]
- Bootstrap BCa CI (Mean): [{bca_lo:,.1f}, {bca_hi:,.1f}]
- Bootstrap BCa CI (Median): [{boot_med_res['bca_low']:,.1f}, {boot_med_res['bca_high']:,.1f}]

## 3. 2027–2030 Compound Poisson–Bootstrap Simulation
- Settings: {n_sims:,} runs | Annual Event Acceleration: {annual_growth*100:+.0f}% | Underreporting Multiplier: {underreport_mult:.1f}x
- End-of-{ai_target_year} Simulated P5 / Median / P95: {sim_p5:,.0f} / {sim_p50:,.0f} / {sim_p95:,.0f}

## 4. AI vs. You Audit
- AI Claimed Mean CI: [{ai_ci_lo:,.0f}, {ai_ci_hi:,.0f}] (Claimed Normal/CLT Valid: {ai_claims_normal})
- AI Predicted {ai_target_year} Cumulative Jobs Cut: {ai_forecast_val:,.0f}
- Empirical Percentile of AI Forecast in Simulation: {emp_percentile:.1f}th percentile
"""
    st.download_button(
        label="Download Statistical Report (.md)",
        data=report_md,
        file_name="ai_white_collar_layoffs_report.md",
        mime="text/markdown",
    )
