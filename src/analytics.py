"""Modul analitik deret waktu: uji stasioneritas, Granger, walk-forward, dan proyeksi ARIMA/SARIMAX."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import norm
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller, grangercausalitytests


def run_stationarity_tests(log_series: pd.Series) -> dict[str, Any]:
    """Menjalankan uji Augmented Dickey-Fuller pada level dan first-difference."""
    lvl = adfuller(log_series.dropna(), autolag="AIC", result_object=False)
    diff1 = adfuller(log_series.diff().dropna(), autolag="AIC", result_object=False)
    return {
        "level_stat": round(float(lvl[0]), 4),
        "level_pvalue": round(float(lvl[1]), 4),
        "level_stationary": bool(lvl[1] < 0.05),
        "diff1_stat": round(float(diff1[0]), 4),
        "diff1_pvalue": round(float(diff1[1]), 6),
        "diff1_stationary": bool(diff1[1] < 0.05),
        "recommended_d": 0 if lvl[1] < 0.01 else 1,
    }


def run_granger_and_ccf(
    df_weekly: pd.DataFrame,
    candidate_cols: list[str] | None = None,
    max_lag: int = 4,
) -> list[dict[str, Any]]:
    """Menguji korelasi silang berjeda dan kausalitas Granger terhadap perubahan log harga."""
    if candidate_cols is None:
        candidate_cols = [
            c
            for c in ["dummy_hujan", "curah_hujan_mm", "suhu_rata_c", "stok_cabai_ton", "nino_34"]
            if c in df_weekly.columns
        ]

    y_diff = df_weekly["log_harga"].diff().dropna()
    results: list[dict[str, Any]] = []

    for col in candidate_cols:
        series = pd.to_numeric(df_weekly[col], errors="coerce")
        if series.dropna().nunique() < 2 or len(series.dropna()) < 20:
            results.append(
                {
                    "variabel": col,
                    "best_lag": None,
                    "ccf_r": None,
                    "granger_f": None,
                    "granger_p": None,
                    "lolos_uji": False,
                    "catatan": "Data kurang atau belum tersedia.",
                }
            )
            continue

        aligned = pd.concat([y_diff, series.loc[y_diff.index]], axis=1).dropna()
        best_ccf_lag = 0
        best_r = 0.0
        for lag in range(0, max_lag + 1):
            shifted = aligned[col].shift(lag)
            valid = pd.concat([aligned["log_harga"], shifted], axis=1).dropna()
            if len(valid) > 10:
                r = float(valid["log_harga"].corr(valid[col]))
                if abs(r) > abs(best_r):
                    best_r = r
                    best_ccf_lag = lag

        granger_data = aligned[["log_harga", col]]
        best_lag = best_ccf_lag
        best_f, min_p = None, 1.0
        granger_error = None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                gc = grangercausalitytests(granger_data, maxlag=max_lag)
            for lag, res in gc.items():
                f_stat, p_val, _, _ = res[0]["ssr_ftest"]
                if p_val < min_p:
                    min_p = float(p_val)
                    best_f = float(f_stat)
                    best_lag = int(lag)
        except Exception as exc:
            granger_error = str(exc)
            min_p = 1.0

        lolos = bool(granger_error is None and min_p < 0.05)
        if granger_error is not None:
            catatan = f"Uji Granger gagal dijalankan: {granger_error}"
        elif lolos:
            catatan = "Signifikan secara statistik (p < 0,05; indikasi prediktif, bukan bukti sebab-akibat)"
        else:
            catatan = "Tidak signifikan sebagai prediktor Granger langsung (p >= 0,05)"

        results.append(
            {
                "variabel": col,
                "best_lag": int(best_lag),
                "ccf_r": round(best_r, 3),
                "granger_f": round(best_f, 3) if best_f is not None else None,
                "granger_p": round(min_p, 4) if granger_error is None else None,
                "lolos_uji": lolos,
                "catatan": catatan,
            }
        )

    return results


def analyze_weather_price_integration(df_integrated: pd.DataFrame) -> dict[str, Any]:
    """Menganalisis hubungan curah hujan & suhu (ERA5) dengan harga cabai (PIHPS)."""
    corr_rows: list[dict[str, Any]] = []
    feature_pairs = [
        ("curah_hujan_mm", "Curah Hujan Mingguan (t)"),
        ("curah_hujan_mm_lag1", "Curah Hujan Lag-1 Minggu (t-1)"),
        ("curah_hujan_mm_lag4", "Curah Hujan Lag-4 Minggu (t-4)"),
        ("suhu_rata_c", "Suhu Rata-Rata Mingguan (t)"),
        ("suhu_rata_c_lag1", "Suhu Rata-Rata Lag-1 Minggu (t-1)"),
        ("suhu_rata_c_lag4", "Suhu Rata-Rata Lag-4 Minggu (t-4)"),
    ]
    targets = [
        ("harga_rp_kg", "Harga Rata-Rata (Rp/kg)"),
        ("wow_pct", "Perubahan Mingguan (%WoW)"),
    ]

    for feat_col, feat_label in feature_pairs:
        if feat_col not in df_integrated.columns:
            continue
        for tgt_col, tgt_label in targets:
            sub = df_integrated[[feat_col, tgt_col]].dropna()
            if len(sub) < 10:
                continue
            pr, pp = stats.pearsonr(sub[feat_col], sub[tgt_col])
            sr, sp = stats.spearmanr(sub[feat_col], sub[tgt_col])
            corr_rows.append(
                {
                    "variabel_cuaca": feat_col,
                    "label_cuaca": feat_label,
                    "target": tgt_col,
                    "label_target": tgt_label,
                    "n_observasi": int(len(sub)),
                    "pearson_r": round(float(pr), 4),
                    "pearson_p": round(float(pp), 6),
                    "spearman_rho": round(float(sr), 4),
                    "spearman_p": round(float(sp), 6),
                    "signifikan_5pct": bool(pp < 0.05 or sp < 0.05),
                }
            )

    rain_median = float(df_integrated["curah_hujan_mm"].median())
    high_rain = df_integrated[df_integrated["curah_hujan_mm"] >= rain_median]
    low_rain = df_integrated[df_integrated["curah_hujan_mm"] < rain_median]
    u_stat, u_pval = stats.mannwhitneyu(
        high_rain["harga_rp_kg"].dropna(),
        low_rain["harga_rp_kg"].dropna(),
        alternative="two-sided",
    )

    high_mean = float(high_rain["harga_rp_kg"].mean())
    low_mean = float(low_rain["harga_rp_kg"].mean())
    selisih_rp = high_mean - low_mean
    selisih_pct = ((high_mean / low_mean) - 1.0) * 100.0 if low_mean > 0 else 0.0

    # Perbandingan dengan dummy musim hujan kalender (Nov-Mar)
    rain_cal = df_integrated[df_integrated["dummy_hujan"] == 1]
    dry_cal = df_integrated[df_integrated["dummy_hujan"] == 0]

    stationarity_weather = {
        col: run_stationarity_tests(df_integrated[col])
        for col in ["curah_hujan_mm", "suhu_rata_c"]
        if col in df_integrated.columns
    }
    granger_weather = run_granger_and_ccf(
        df_integrated,
        candidate_cols=[c for c in ["curah_hujan_mm", "suhu_rata_c"] if c in df_integrated.columns],
        max_lag=4,
    )

    return {
        "correlations": corr_rows,
        "rainfall_regime_comparison": {
            "median_threshold_mm": round(rain_median, 2),
            "high_rain_weeks": int(len(high_rain)),
            "low_rain_weeks": int(len(low_rain)),
            "high_rain_mean_price_rp": round(high_mean, 0),
            "high_rain_median_price_rp": round(float(high_rain["harga_rp_kg"].median()), 0),
            "high_rain_mean_wow_pct": round(float(high_rain["wow_pct"].mean()), 2),
            "low_rain_mean_price_rp": round(low_mean, 0),
            "low_rain_median_price_rp": round(float(low_rain["harga_rp_kg"].median()), 0),
            "low_rain_mean_wow_pct": round(float(low_rain["wow_pct"].mean()), 2),
            "price_diff_rp": round(selisih_rp, 0),
            "price_premium_pct": round(selisih_pct, 2),
            "mannwhitney_u": round(float(u_stat), 1),
            "mannwhitney_p": round(float(u_pval), 6),
        },
        "calendar_vs_era5": {
            "wet_months_nov_mar_mean_rain_mm": round(float(rain_cal["curah_hujan_mm"].mean()), 2),
            "dry_months_apr_oct_mean_rain_mm": round(float(dry_cal["curah_hujan_mm"].mean()), 2),
            "wet_months_mean_temp_c": round(float(rain_cal["suhu_rata_c"].mean()), 2),
            "dry_months_mean_temp_c": round(float(dry_cal["suhu_rata_c"].mean()), 2),
        },
        "stationarity_weather": stationarity_weather,
        "granger_weather": granger_weather,
        "look_ahead_audit": {
            "safe_for_direct_sarimax_exog": False,
            "reason": (
                "Observasi curah hujan/suhu aktual ERA5 pada minggu t+h belum tersedia saat melakukan "
                "prediksi di origin t. Oleh karena itu, model ARIMA(1,1,1) dan SARIMAX(1,1,1)+dummy_hujan "
                "eksisting dipertahankan agar bebas dari look-ahead bias; variabel cuaca aktual dianalisis "
                "menggunakan korelasi berjeda (lag 1 & lag 4) dan uji Granger."
            ),
        },
    }


def _calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0)
    return {"mae": round(mae, 0), "rmse": round(rmse, 0), "mape": round(mape, 2)}


def evaluate_walk_forward(
    df_weekly: pd.DataFrame,
    horizons: tuple[int, ...] = (1, 4),
    n_test_origins: int = 30,
    order: tuple[int, int, int] = (1, 1, 1),
    exog_cols: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Menjalankan evaluasi walk-forward (rolling-origin) antara Naive, ARIMA, dan SARIMAX."""
    if exog_cols is None:
        exog_cols = ["dummy_hujan"] if "dummy_hujan" in df_weekly.columns else []

    n = len(df_weekly)
    split_idx = max(52, n - n_test_origins)
    rows: list[dict[str, Any]] = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for h in horizons:
            y_true, p_naive, p_arima, p_sarimax = [], [], [], []

            for t in range(split_idx, n - h + 1):
                train_y = df_weekly["log_harga"].iloc[:t]
                actual = float(df_weekly["harga_rp_kg"].iloc[t + h - 1])
                naive_val = float(df_weekly["harga_rp_kg"].iloc[t - 1])

                mod_arima = SARIMAX(
                    train_y,
                    order=order,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                ).fit(disp=False)
                fc_arima = float(np.exp(mod_arima.forecast(steps=h).iloc[-1]))

                y_true.append(actual)
                p_naive.append(naive_val)
                p_arima.append(fc_arima)

                if exog_cols:
                    train_x = df_weekly[exog_cols].iloc[:t]
                    test_x = df_weekly[exog_cols].iloc[t : t + h]
                    mod_sx = SARIMAX(
                        train_y,
                        exog=train_x,
                        order=order,
                        enforce_stationarity=False,
                        enforce_invertibility=False,
                    ).fit(disp=False)
                    fc_sx = float(np.exp(mod_sx.forecast(steps=h, exog=test_x).iloc[-1]))
                    p_sarimax.append(fc_sx)

            yt_arr = np.array(y_true)
            m_nv = _calc_metrics(yt_arr, np.array(p_naive))
            m_ar = _calc_metrics(yt_arr, np.array(p_arima))

            order_str = f"({order[0]},{order[1]},{order[2]})"
            rows.append(
                {
                    "horizon_minggu": h,
                    "n_origins": len(y_true),
                    "model": "Baseline Naive (yt = yt-1)",
                    **m_nv,
                    "vs_naive_delta_mape": 0.0,
                    "unggul_dari_naive": False,
                }
            )
            rows.append(
                {
                    "horizon_minggu": h,
                    "n_origins": len(y_true),
                    "model": f"ARIMA{order_str}",
                    **m_ar,
                    "vs_naive_delta_mape": round(m_ar["mape"] - m_nv["mape"], 2),
                    "unggul_dari_naive": bool(m_ar["mape"] < m_nv["mape"]),
                }
            )

            if exog_cols:
                m_sx = _calc_metrics(yt_arr, np.array(p_sarimax))
                rows.append(
                    {
                        "horizon_minggu": h,
                        "n_origins": len(y_true),
                        "model": f"SARIMAX{order_str} + {'+'.join(exog_cols)}",
                        **m_sx,
                        "vs_naive_delta_mape": round(m_sx["mape"] - m_nv["mape"], 2),
                        "unggul_dari_naive": bool(m_sx["mape"] < m_nv["mape"]),
                    }
                )

    return rows


def forecast_future(
    df_weekly: pd.DataFrame,
    steps: int = 8,
    model_choice: str = "ARIMA(1,1,1)",
    order: tuple[int, int, int] = (1, 1, 1),
    exog_cols: list[str] | None = None,
    threshold_rp: float = 70000.0,
) -> pd.DataFrame:
    """Menghasilkan proyeksi harga 1–8 minggu lengkap dengan pita interval 80% & 95% serta probabilitas ambang."""
    if exog_cols is None:
        exog_cols = ["dummy_hujan"] if ("SARIMAX" in model_choice and "dummy_hujan" in df_weekly.columns) else []

    last_date = df_weekly["week_start"].iloc[-1]
    future_dates = pd.date_range(last_date + pd.Timedelta(days=7), periods=steps, freq="7D")
    last_price = float(df_weekly["harga_rp_kg"].iloc[-1])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if "SARIMAX" in model_choice and exog_cols:
            train_x = df_weekly[exog_cols]
            future_x = pd.DataFrame(index=range(steps))
            for col in exog_cols:
                if col == "dummy_hujan":
                    future_x[col] = future_dates.month.isin([11, 12, 1, 2, 3]).astype(int)
                else:
                    future_x[col] = float(df_weekly[col].iloc[-1])
            model = SARIMAX(
                df_weekly["log_harga"],
                exog=train_x,
                order=order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False)
            fc = model.get_forecast(steps=steps, exog=future_x)
        else:
            model = SARIMAX(
                df_weekly["log_harga"],
                order=order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False)
            fc = model.get_forecast(steps=steps)

    mean_log = fc.predicted_mean.values
    se_log = fc.se_mean.values
    ci_80 = fc.conf_int(alpha=0.20).values
    ci_95 = fc.conf_int(alpha=0.05).values

    log_thresh = np.log(threshold_rp)
    prob_above_thresh = (1.0 - norm.cdf((log_thresh - mean_log) / np.maximum(se_log, 1e-6))) * 100.0

    return pd.DataFrame(
        {
            "horizon_minggu": np.arange(1, steps + 1),
            "week_target": future_dates,
            "harga_prediksi": np.round(np.exp(mean_log), 0),
            "harga_naive": np.full(steps, round(last_price, 0)),
            "ci_lower_80": np.round(np.exp(ci_80[:, 0]), 0),
            "ci_upper_80": np.round(np.exp(ci_80[:, 1]), 0),
            "ci_lower_95": np.round(np.exp(ci_95[:, 0]), 0),
            "ci_upper_95": np.round(np.exp(ci_95[:, 1]), 0),
            "prob_tembus_70k_pct": np.round(prob_above_thresh, 1),
        }
    )
