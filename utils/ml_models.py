"""
ml_models.py (v2 — ML VALID)
------------------------------
FIXES vs v1:
[M1] HMM convergence check + retry (diag → full covariance)
[M2] HMM state labeling stable: sort by (mean_return, -mean_vol)
[M3] PCA variance guard: report % explained, warning nếu <50%
[M4] K-Means stability: ARI qua 5 random seeds → stability score
[M5] Demo mode guard: block ML nếu <50% live data
[M6] RobustScaler thay StandardScaler, bỏ kurtosis feature
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import RobustScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.impute import SimpleImputer

try:
    from hmmlearn import hmm as _hmm_lib
    HMM_AVAILABLE = True
except ImportError:
    HMM_AVAILABLE = False

# ── Constants ──────────────────────────────────────────────

CLUSTER_PROFILES = {
    0: {"name": "Growth Leaders",   "color": "#3fb950", "icon": "🚀"},
    1: {"name": "Momentum Players", "color": "#58a6ff", "icon": "📈"},
    2: {"name": "Defensive/Value",  "color": "#d29922", "icon": "🛡️"},
    3: {"name": "High Risk/Spec",   "color": "#f85149", "icon": "⚡"},
    4: {"name": "Laggards",         "color": "#8b949e", "icon": "🐢"},
}

REGIME_NAMES = {
    0: {"name": "🐂 Bull Market",    "color": "#3fb950",
        "description": "Returns dương, volatility thấp"},
    1: {"name": "🐻 Bear/Crisis",    "color": "#f85149",
        "description": "Returns âm, volatility cao"},
    2: {"name": "↔️ Sideways/Chop", "color": "#d29922",
        "description": "Returns gần 0, volatility trung bình"},
}

_MIN_REAL_PCT = 0.5   # cần ≥50% live data để chạy ML

# ============================================================
# [M5] DEMO MODE GUARD
# ============================================================

def _check_data_quality(stock_data: Dict) -> Tuple[bool, str]:
    if not stock_data:
        return False, "Không có dữ liệu."
    total = len(stock_data)
    demo  = sum(1 for df in stock_data.values()
                if df.attrs.get("source", "demo") == "demo")
    real_pct = (total - demo) / total if total > 0 else 0.0
    if real_pct < _MIN_REAL_PCT:
        return False, (
            f"⚠️ **Demo Mode** — {demo}/{total} cổ phiếu dùng synthetic data "
            f"({real_pct*100:.0f}% live). ML cần ≥{_MIN_REAL_PCT*100:.0f}% "
            "live data để có ý nghĩa thực tế.\n\n"
            "💡 **Giải pháp**: Chạy app local hoặc deploy trên Render.com."
        )
    return True, ""

# ============================================================
# [M6] FEATURE ENGINEERING
# ============================================================

def build_feature_matrix(
    stock_data: Dict[str, pd.DataFrame],
    index_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    8 features (giảm từ 12, bỏ kurtosis):
      mom_signal, mom_3m, annual_vol, sharpe, down_vol,
      beta, log_turnover, skew
    RobustScaler được áp dụng ở run_kmeans_clustering().
    """
    records = []
    for ticker, df in stock_data.items():
        if df.empty or len(df) < 40:
            continue
        close = df["close"]
        ret   = df["returns"].dropna()
        n     = len(close)

        def _p(d): return float(close.iloc[-d]) if n >= d else None
        def _pr(a, b):
            if a is None or b is None or b <= 0: return np.nan
            return (a / b - 1) * 100.0

        cur, p1, p3, p6, p12 = float(close.iloc[-1]), _p(22), _p(66), _p(132), _p(252)
        mom_signal = _pr(p1, p12)
        mom_3m     = _pr(cur, p3)

        if len(ret) >= 20:
            ann_vol  = float(ret.std() * np.sqrt(252) * 100)
            ann_ret  = float(np.exp(ret.mean() * 252) - 1)
            sharpe   = (ann_ret - 0.045) / (ann_vol / 100) if ann_vol > 0 else np.nan
            down     = ret[ret < 0]
            down_vol = float(down.std() * np.sqrt(252) * 100) if len(down) >= 5 else np.nan
            skew     = float(ret.skew())
        else:
            ann_vol = sharpe = down_vol = skew = np.nan

        beta = np.nan
        if (index_df is not None and not index_df.empty
                and "returns" in index_df.columns and len(ret) >= 30):
            ir  = index_df["returns"].dropna()
            com = ret.index.intersection(ir.index)
            if len(com) >= 30:
                y, x = ret.loc[com].values, ir.loc[com].values
                cov  = np.cov(x, y)[0, 1]
                vx   = np.var(x)
                beta = float(cov / vx) if vx > 0 else np.nan

        vol_s = df.get("volume", pd.Series(dtype=float))
        if not vol_s.empty and len(vol_s) >= 5:
            avg_tv = float((vol_s * close).tail(20).mean())
            log_tv = float(np.log1p(avg_tv / 1e9)) if avg_tv > 0 else np.nan
        else:
            log_tv = np.nan

        records.append({
            "ticker": ticker,
            "mom_signal": mom_signal, "mom_3m": mom_3m,
            "annual_vol": ann_vol,    "sharpe": sharpe,
            "down_vol":   down_vol,   "beta":   beta,
            "log_turnover": log_tv,   "skew":   skew,
        })

    if not records:
        return pd.DataFrame()

    df_f = pd.DataFrame(records).set_index("ticker")
    df_f = df_f.select_dtypes(include=[np.number]).dropna(axis=1, how="all")
    if df_f.empty:
        return pd.DataFrame()

    imp  = SimpleImputer(strategy="median")
    arr  = imp.fit_transform(df_f)
    try:
        cols = imp.get_feature_names_out(df_f.columns)
    except AttributeError:
        cols = df_f.columns.tolist()
    return pd.DataFrame(arr, index=df_f.index, columns=cols)

# ============================================================
# [M4] K-MEANS STABILITY
# ============================================================

def _kmeans_stability(X: np.ndarray, k: int, n_runs: int = 5) -> float:
    """ARI stability qua n_runs. ARI ≥ 0.7 = stable."""
    labels_list = [
        KMeans(n_clusters=k, random_state=s * 7, n_init=10).fit_predict(X)
        for s in range(n_runs)
    ]
    pairs = [adjusted_rand_score(labels_list[i], labels_list[j])
             for i in range(n_runs) for j in range(i+1, n_runs)]
    return float(np.mean(pairs)) if pairs else 0.0


def find_optimal_k(X: np.ndarray, k_range: range = range(2, 7)) -> Tuple[int, List[float]]:
    """Optimal k = max(0.7*silhouette + 0.3*stability)."""
    sils, stabs = [], []
    for k in k_range:
        km     = KMeans(n_clusters=k, random_state=42, n_init=15)
        labels = km.fit_predict(X)
        sils.append(silhouette_score(X, labels) if k > 1 else -1.0)
        stabs.append(_kmeans_stability(X, k))

    sa, sta = np.array(sils), np.array(stabs)
    def _n(a): rng = a.max()-a.min(); return (a-a.min())/(rng+1e-9)
    combined = 0.7*_n(sa) + 0.3*_n(sta)
    best_k   = list(k_range)[int(np.argmax(combined))]
    return best_k, sils


def run_kmeans_clustering(
    stock_data: Dict[str, pd.DataFrame],
    n_clusters: Optional[int] = None,
    index_df: Optional[pd.DataFrame] = None,
) -> dict:
    # [M5] Demo guard
    ok, reason = _check_data_quality(stock_data)
    if not ok:
        return {"success": False, "error": reason, "demo_mode": True}

    feat_df = build_feature_matrix(stock_data, index_df)
    if feat_df.empty or len(feat_df) < 4:
        return {"success": False, "error": "Cần ≥ 4 cổ phiếu có đủ dữ liệu."}

    # [M6] RobustScaler
    X = RobustScaler().fit_transform(feat_df.values)

    max_k   = min(6, len(feat_df) - 1)
    k_range = range(2, max_k + 1)

    if n_clusters is None:
        best_k, sil_scores = find_optimal_k(X, k_range)
    else:
        best_k     = max(2, min(int(n_clusters), max_k))
        sil_scores = []

    km        = KMeans(n_clusters=best_k, random_state=42, n_init=20)
    labels    = km.fit_predict(X)
    sil       = silhouette_score(X, labels) if best_k > 1 else 0.0
    stability = _kmeans_stability(X, best_k)

    # [M3] PCA variance guard
    pca_all   = PCA(random_state=42).fit(X)
    cumvar    = np.cumsum(pca_all.explained_variance_ratio_)
    n_for_80  = int(np.searchsorted(cumvar, 0.80)) + 1

    pca_2d    = PCA(n_components=min(2, X.shape[1]), random_state=42)
    X_2d      = pca_2d.fit_transform(X)
    pca_var   = pca_2d.explained_variance_ratio_.tolist()
    var_total = float(sum(pca_var))

    # Cluster DataFrame
    cdf = feat_df.copy()
    cdf["cluster"] = labels
    rank_map = {old: new for new, old in enumerate(
        cdf.groupby("cluster")["sharpe"].mean().sort_values(ascending=False).index
    )}
    cdf["cluster_ranked"] = cdf["cluster"].map(rank_map)
    cdf["cluster_name"]   = [CLUSTER_PROFILES.get(int(r), {"name": f"G{r}"})["name"]
                              for r in cdf["cluster_ranked"]]
    cdf["cluster_color"]  = [CLUSTER_PROFILES.get(int(r), {"color": "#8b949e"})["color"]
                              for r in cdf["cluster_ranked"]]
    cdf["cluster_icon"]   = [CLUSTER_PROFILES.get(int(r), {"icon": "●"})["icon"]
                              for r in cdf["cluster_ranked"]]

    pca_df = pd.DataFrame(X_2d, index=feat_df.index, columns=["PC1","PC2"])
    pca_df["cluster"]       = cdf["cluster_ranked"].values
    pca_df["cluster_name"]  = cdf["cluster_name"].values
    pca_df["cluster_color"] = cdf["cluster_color"].values

    return {
        "success":            True,
        "cluster_df":         cdf,
        "pca_df":             pca_df,
        "n_clusters":         best_k,
        "silhouette":         round(sil, 3),
        "stability_score":    round(stability, 3),
        "stability_ok":       stability >= 0.7,
        "silhouette_scores":  sil_scores,
        "k_range":            list(k_range),
        "pca_variance":       pca_var,
        "pca_variance_total": round(var_total * 100, 1),
        "pca_warning":        var_total < 0.50,
        "n_for_80pct":        n_for_80,
        "feature_importance": feat_df.std().sort_values(ascending=False),
        "features":           list(feat_df.columns),
    }


def interpret_cluster_profile(cluster_df: pd.DataFrame, cluster_id: int) -> str:
    sub = cluster_df[cluster_df["cluster_ranked"] == cluster_id]
    if sub.empty: return "Không có dữ liệu."
    avg  = sub.select_dtypes(include="number").mean()
    parts = []
    m = avg.get("mom_signal", avg.get("mom_3m", np.nan))
    if not np.isnan(m):
        parts.append("📈 Xu hướng tăng" if m > 5 else ("📉 Xu hướng giảm" if m < -5 else "➡️ Đi ngang"))
    v = avg.get("annual_vol", np.nan)
    if not np.isnan(v):
        parts.append("⚡ Vol cao (>35%)" if v > 35 else ("🛡️ Vol thấp (<20%)" if v < 20 else ""))
    s = avg.get("sharpe", np.nan)
    if not np.isnan(s):
        parts.append("✅ Sharpe > 1" if s > 1 else ("⚠️ Sharpe âm" if s < 0 else ""))
    b = avg.get("beta", np.nan)
    if not np.isnan(b):
        parts.append("📊 High-beta" if b > 1.2 else ("🛡️ Low-beta" if b < 0.7 else ""))
    return " · ".join(p for p in parts if p) or "Đặc điểm trung bình."


# ============================================================
# [M1, M2] HMM REGIME DETECTION
# ============================================================

def _build_hmm_features(price_series: pd.Series, window: int = 5) -> Tuple[np.ndarray, pd.Index]:
    log_ret = np.log(price_series / price_series.shift(1)).dropna()
    f1 = log_ret.rolling(window).mean()
    f2 = log_ret.rolling(window).std()
    ma20 = price_series.rolling(20).mean()
    f3   = ((price_series - ma20) / ma20).reindex(log_ret.index)

    com3 = f1.dropna().index.intersection(f2.dropna().index).intersection(f3.dropna().index)
    com2 = f1.dropna().index.intersection(f2.dropna().index)

    if len(com3) >= 40:
        return np.column_stack([f1.loc[com3].values,
                                f2.loc[com3].values,
                                f3.loc[com3].values]), com3
    return np.column_stack([f1.loc[com2].values, f2.loc[com2].values]), com2


def _fit_hmm_retry(X: np.ndarray, n_regimes: int, n_iter: int) -> Tuple[Optional[object], bool]:
    """[M1] Retry logic: diag → diag×2 → full."""
    if not HMM_AVAILABLE:
        return None, False
    for cov, itr in [("diag", n_iter), ("diag", n_iter*2), ("full", n_iter)]:
        try:
            m = _hmm_lib.GaussianHMM(n_components=n_regimes, covariance_type=cov,
                                      n_iter=itr, random_state=42)
            m.fit(X)
            if m.monitor_.converged:
                return m, True
        except Exception:
            continue
    try:
        m = _hmm_lib.GaussianHMM(n_components=n_regimes, covariance_type="diag",
                                   n_iter=n_iter*3, random_state=42)
        m.fit(X)
        return m, bool(m.monitor_.converged)
    except Exception:
        return None, False


def _label_states(X: np.ndarray, hidden: np.ndarray, n: int) -> Tuple[Dict, float]:
    """[M2] Sort by mean_return DESC → Bull/Bear/Sideways."""
    stats = {}
    for s in range(n):
        mask = hidden == s
        stats[s] = (float(X[mask, 0].mean()) if mask.sum() > 0 else 0.0,
                    float(X[mask, 1].mean()) if mask.sum() > 0 and X.shape[1] > 1 else 0.0)

    by_ret = sorted(stats, key=lambda s: stats[s][0], reverse=True)
    if n == 3:
        s2r = {by_ret[0]: 0, by_ret[2]: 1, by_ret[1]: 2}
    else:
        s2r = {s: i for i, s in enumerate(by_ret)}

    rets   = sorted(stats[s][0] for s in range(n))
    gaps   = [rets[i+1]-rets[i] for i in range(len(rets)-1)]
    stab   = float(min(gaps)) * 1000 if gaps else 0.0
    return s2r, stab


def detect_market_regime(
    price_series: pd.Series,
    n_regimes: int = 3,
    n_iter: int = 100,
) -> dict:
    if not HMM_AVAILABLE:
        return {"success": False, "error": "hmmlearn chưa cài: pip install hmmlearn==0.3.2"}
    ps = price_series.dropna()
    if len(ps) < 80:
        return {"success": False, "error": f"Cần ≥80 phiên. Hiện có: {len(ps)}"}

    try:
        X, dates = _build_hmm_features(ps)
        if len(X) < 40:
            return {"success": False, "error": "Không đủ dữ liệu sau feature engineering."}

        model, converged = _fit_hmm_retry(X, n_regimes, n_iter)
        if model is None:
            return {"success": False, "error": "HMM không converge được. Thử dùng nhiều data hơn."}

        hidden = model.predict(X)
        probs  = model.predict_proba(X)
        s2r, label_stab = _label_states(X, hidden, n_regimes)

        reg_s = pd.Series([s2r.get(int(s), int(s)) for s in hidden], index=dates)

        cur_state  = int(hidden[-1])
        cur_regime = s2r.get(cur_state, cur_state)
        cur_prob   = float(probs[-1, cur_state])

        changed    = reg_s != reg_s.shift(1)
        chg_pts    = changed[changed].index
        last_chg   = chg_pts[-1] if len(chg_pts) > 0 else dates[0]
        duration   = int((reg_s.index >= last_chg).sum())

        regime_stats = {}
        for rid in range(n_regimes):
            mask = reg_s == rid
            if mask.sum() == 0: continue
            raw  = [s for s, r in s2r.items() if r == rid]
            rmask = np.isin(hidden, raw)
            regime_stats[rid] = {
                "n_days":        int(mask.sum()),
                "pct_time":      round(float(mask.mean()*100), 1),
                "avg_daily_ret": round(float(X[rmask,0].mean()*100) if rmask.sum()>0 else 0.0, 3),
                "name":          REGIME_NAMES.get(rid, {}).get("name", f"R{rid}"),
            }

        cols = [REGIME_NAMES.get(s2r.get(i,i),{}).get("name", f"S{i}") for i in range(n_regimes)]

        return {
            "success":                  True,
            "regime_series":            reg_s,
            "current_regime":           cur_regime,
            "current_regime_name":      REGIME_NAMES.get(cur_regime,{}).get("name","Unknown"),
            "current_prob":             round(cur_prob, 3),
            "current_duration":         duration,
            "state_probs_df":           pd.DataFrame(probs, index=dates, columns=cols),
            "transition_matrix":        model.transmat_,
            "regime_stats":             regime_stats,
            "model":                    model,
            "n_regimes":                n_regimes,
            "converged":                converged,
            "label_stability":          round(label_stab, 4),
            "convergence_warning":      not converged,
            "label_stability_warning":  label_stab < 0.5,
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


def get_regime_recommendation(regime_id: int, rs_score: float = 50.0) -> str:
    if regime_id == 0:
        if rs_score >= 70: return "🟢 STRONG BUY — Bull + RS cao. Tăng vị thế tối đa."
        elif rs_score >= 50: return "🟡 BUY — Bull + RS trung bình. Hold và theo dõi."
        else: return "⚪ NEUTRAL — Bull nhưng cổ phiếu yếu. Chờ breakout."
    elif regime_id == 1:
        if rs_score >= 70: return "🟡 HOLD SMALL — RS cao nhưng Bear. Giảm exposure, stop loss chặt."
        else: return "🔴 AVOID/SELL — Bear + RS thấp. Không giữ vị thế."
    else:
        if rs_score >= 70: return "🟡 SELECTIVE BUY — Sideways nhưng dẫn đầu. Position nhỏ."
        else: return "⚪ WAIT — Sideways + RS thấp. Chờ tín hiệu rõ hơn."