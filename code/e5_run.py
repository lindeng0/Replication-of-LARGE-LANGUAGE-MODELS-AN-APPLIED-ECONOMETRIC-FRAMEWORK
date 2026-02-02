# experiment5_run.py
# Example of terminal code:
# python e5_run.py --csv "e2_1500.csv" --outdir ".\exp5_out" --pool_n 1500 --pool_mode random --sample_n 750 --sims 1000 --workers 10 --write_chunk 0

import os, re, math, argparse, time
from typing import List, Tuple, Dict, Any

import numpy as np
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

# avoid BLAS oversubscription (important on Windows too)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

# -----------------------------
# Defaults aligned to Appendix D.2 / C.2.2
# -----------------------------
GT_COL_DEFAULT = "gt_pap_majortopic"
LLM_LABEL_REGEX_DEFAULT = r".+_category__.+"

TOPICS_DEFAULT = "1,2,3,4,5,6,7,8,9,10,12,13,14,15,16,17,18,19,20,21"
USE_W_DEFAULT = "Democrat,SenateOrigin,DW1"
REVEAL_FRACS_DEFAULT = "0.025,0.05,0.10,0.25,0.50"

MIN_N_PER_TOPIC_DEFAULT = 10
EPS_DEFAULT = 1e-12

MODEL_CANON = {
    "gpt_3_5_turbo": "GPT-3.5-Turbo",
    "gpt-3.5-turbo": "GPT-3.5-Turbo",
    "GPT-3.5-Turbo": "GPT-3.5-Turbo",
    "gpt_4o": "GPT-4o",
    "gpt-4o": "GPT-4o",
    "GPT-4o": "GPT-4o",
    "gpt_4o_mini": "GPT-4o-mini",
    "gpt-4o-mini": "GPT-4o-mini",
    "GPT-4o-mini": "GPT-4o-mini",
    "gpt_5_mini": "GPT-5-mini",
    "gpt-5-mini": "GPT-5-mini",
    "GPT-5-mini": "GPT-5-mini",
    "gpt_5_nano": "GPT-5-nano",
    "gpt-5-nano": "GPT-5-nano",
    "GPT-5-nano": "GPT-5-nano",
}

def canon_model(m: str) -> str:
    m = str(m).strip()
    return MODEL_CANON.get(m, m)

def robust_read_csv(path: str, dtype=str) -> pd.DataFrame:
    try:
        return pd.read_csv(path, dtype=dtype)
    except Exception:
        try:
            return pd.read_csv(path, dtype=dtype, engine="python")
        except Exception:
            return pd.read_csv(path, dtype=dtype, engine="python", on_bad_lines="skip")

def parse_label_col(col: str) -> Tuple[str, str]:
    # expects: <prompt>_category__<model>
    m = re.match(r"^(?P<prompt>.+)_category__(?P<model>.+)$", col)
    if not m:
        return None, None
    return m.group("prompt"), canon_model(m.group("model"))

def safe_cov(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return np.nan
    return float(np.cov(x, y, ddof=1)[0, 1])

def var_of_mean(x: np.ndarray) -> float:
    n = len(x)
    if n < 2:
        return np.nan
    return float(np.var(x, ddof=1) / n)

def cov_of_means(x: np.ndarray, y: np.ndarray) -> float:
    n = len(x)
    if n < 2:
        return np.nan
    c = safe_cov(x, y)
    return float(c / n) if np.isfinite(c) else np.nan

def onehot_from_labels(labels: np.ndarray, topic_to_idx: Dict[int, int], K: int) -> np.ndarray:
    """
    labels: int array of topic ids (must be in topic_to_idx)
    returns: (n, K) float32 one-hot
    """
    n = len(labels)
    X = np.zeros((n, K), dtype=np.float32)
    idx = np.array([topic_to_idx.get(int(v), -1) for v in labels], dtype=int)
    good = idx >= 0
    X[np.arange(n)[good], idx[good]] = 1.0
    return X

def ols_dummies_no_intercept(W: np.ndarray, X_onehot: np.ndarray, eps: float = EPS_DEFAULT):
    """
    OLS of W on one-hot dummies (no intercept).
    beta_j = mean(W | dummy=j) on sample.
    IMPORTANT FIX: avoid 0 * NaN propagation by replacing NaN beta with 0 in fitted.
    """
    n = len(W)
    K = X_onehot.shape[1]
    if n < 5:
        return np.full(K, np.nan), np.full(K, np.nan), np.nan, np.zeros(K), 0

    n_j = X_onehot.sum(axis=0).astype(float)  # counts
    K_eff = int((n_j > 0).sum())

    beta = np.full(K, np.nan, dtype=float)
    for j in range(K):
        if n_j[j] > 0:
            beta[j] = float((X_onehot[:, j] * W).sum() / n_j[j])

    # ---- CRITICAL: prevent 0 * NaN -> NaN ----
    beta0 = np.where(np.isfinite(beta), beta, 0.0)
    fitted = X_onehot @ beta0  # (n,)

    resid = W - fitted
    dof = max(1, n - K_eff)
    s2 = float((resid * resid).sum() / dof)

    se = np.full(K, np.nan, dtype=float)
    for j in range(K):
        if n_j[j] > 0:
            se[j] = math.sqrt(max(eps, s2) / n_j[j])

    return beta, se, s2, n_j, K_eff

# =========================
# Globals per worker
# =========================
G: Dict[str, Any] = {}

def worker_init(csv_path: str,
                gt_col: str,
                llm_label_regex: str,
                topics: List[int],
                use_w: List[str],
                sample_n: int,
                pool_n: int | None,
                pool_mode: str,
                random_seed: int,
                min_n_per_topic: int,
                eps: float):

    df = robust_read_csv(csv_path, dtype=str).copy()

    label_cols = [c for c in df.columns if re.match(llm_label_regex, c)]
    if not label_cols:
        raise ValueError("No LLM label columns found. Check --llm_regex.")
    triples = []
    for c in label_cols:
        p, m = parse_label_col(c)
        if p is None:
            continue
        triples.append((p, m, c))
    if not triples:
        raise ValueError("Parsed no (prompt, model, col) triples from label cols.")

    if gt_col not in df.columns:
        raise ValueError(f"Ground truth column '{gt_col}' not found in CSV.")
    df[gt_col] = pd.to_numeric(df[gt_col], errors="coerce")

    # DW1
    if "DW1" in df.columns:
        df["DW1"] = pd.to_numeric(df["DW1"], errors="coerce")
    else:
        df["DW1"] = np.nan

    # Democrat
    if "Democrat" in df.columns:
        df["Democrat"] = pd.to_numeric(df["Democrat"], errors="coerce")
    else:
        def make_democrat(row):
            sp = str(row.get("sponsor_party", "")).strip().upper()
            if sp in ["D", "DEMOCRAT"]:
                return 1.0
            if sp in ["R", "REPUBLICAN"]:
                return 0.0
            for k in ["party_code", "party"]:
                v = str(row.get(k, "")).strip().upper()
                if v in ["D", "DEMOCRAT", "100"]:
                    return 1.0
                if v in ["R", "REPUBLICAN", "200"]:
                    return 0.0
            return np.nan
        df["Democrat"] = df.apply(make_democrat, axis=1)

    # SenateOrigin
    if "SenateOrigin" in df.columns:
        df["SenateOrigin"] = pd.to_numeric(df["SenateOrigin"], errors="coerce")
    else:
        def make_senate_origin(row):
            bt = str(row.get("bill_type", "")).strip().upper()
            if bt.startswith("S"):
                return 1.0
            if bt.startswith("H"):
                return 0.0
            bid = str(row.get("bill_id", "")).strip().upper()
            m = re.match(r"^\d+-([A-Z]+)-\d+$", bid)
            if m:
                t = m.group(1)
                if t.startswith("S"):
                    return 1.0
                if t.startswith("H"):
                    return 0.0
            return np.nan
        df["SenateOrigin"] = df.apply(make_senate_origin, axis=1)

    # usable pool: need GT and all W
    use_rows = df[df[gt_col].notna()].copy()
    use_rows = use_rows.dropna(subset=use_w).copy()
    n_pool_full = len(use_rows)
    if n_pool_full < 200:
        raise ValueError(f"Too few usable rows after cleaning: {n_pool_full}")

    # restrict pool_n (after cleaning)
    if pool_n is not None and pool_n > 0 and pool_n < n_pool_full:
        if pool_mode == "first":
            use_rows = use_rows.iloc[:pool_n].copy()
        elif pool_mode == "random":
            rng = np.random.default_rng(random_seed)
            pick = rng.choice(n_pool_full, size=pool_n, replace=False)
            use_rows = use_rows.iloc[pick].copy()
        else:
            raise ValueError("pool_mode must be 'first' or 'random'.")

    # topics mapping
    topics = [int(v) for v in topics]
    topic_to_idx = {int(v): i for i, v in enumerate(topics)}
    K = len(topics)

    # filter GT to topic set (drop 99 etc.)
    gt_int = use_rows[gt_col].astype(int).to_numpy()
    in_set = np.array([int(v) in topic_to_idx for v in gt_int], dtype=bool)
    use_rows2 = use_rows.loc[in_set].copy().reset_index(drop=True)
    if len(use_rows2) < 200:
        raise ValueError(f"Too few usable rows after filtering GT to topic set: {len(use_rows2)}")

    n_pool = len(use_rows2)
    if sample_n > n_pool:
        sample_n = n_pool

    # -------- Target regression α* on full pool (ground truth) --------
    gt2 = use_rows2[gt_col].astype(int).to_numpy()
    V_true = onehot_from_labels(gt2, topic_to_idx, K)  # (N, K)

    targets: Dict[Tuple[str, int], float] = {}  # (W, topic) -> alpha*_topic = mean(W|topic)
    for w in use_w:
        W_full = use_rows2[w].to_numpy(dtype=float)
        beta_star, _, _, _, _ = ols_dummies_no_intercept(W_full, V_true, eps=eps)
        for v in topics:
            j = topic_to_idx[v]
            targets[(w, int(v))] = float(beta_star[j]) if np.isfinite(beta_star[j]) else np.nan

    G.clear()
    G["df"] = use_rows2
    G["n_pool"] = n_pool
    G["sample_n"] = sample_n
    G["gt_col"] = gt_col
    G["topics"] = topics
    G["topic_to_idx"] = topic_to_idx
    G["K"] = K
    G["use_w"] = list(use_w)
    G["triples"] = list(triples)
    G["targets"] = targets
    G["min_n_per_topic"] = int(min_n_per_topic)
    G["eps"] = float(eps)
    G["base_seed"] = int(random_seed)

def run_one_sim(task: Tuple[float, int]) -> List[Dict[str, Any]]:
    """
    One simulation for one reveal fraction.
    D2 only (LLM labels as covariates), per Appendix C.2.2 / D.2.
    Implementation choice (closer to paper's MC wording):
      - Plug-in computed on the full random sample (including later-revealed validation subset).
      - Debiased uses primary moments on full sample + validation correction moments on revealed subset.
      - Validation-only uses validation subset with true labels.
    """
    reveal_frac, sim_id = task
    df = G["df"]
    n_pool = G["n_pool"]
    sample_n = G["sample_n"]
    gt_col = G["gt_col"]
    topics = G["topics"]
    topic_to_idx = G["topic_to_idx"]
    K = G["K"]
    use_w = G["use_w"]
    triples = G["triples"]
    targets = G["targets"]
    min_n = G["min_n_per_topic"]
    eps = G["eps"]
    base_seed = G["base_seed"]

    ss = np.random.SeedSequence([base_seed, int(round(reveal_frac * 1_000_000)), int(sim_id)])
    rng = np.random.default_rng(ss)

    VAL_N = max(1, int(round(sample_n * float(reveal_frac))))

    idx = rng.choice(n_pool, size=sample_n, replace=False)
    samp = df.iloc[idx].copy()

    val_pos = rng.choice(len(samp), size=min(VAL_N, len(samp)), replace=False)
    val = samp.iloc[val_pos].copy()

    out: List[Dict[str, Any]] = []

    for prompt, model, col in triples:
        vhat_s = pd.to_numeric(samp[col], errors="coerce")
        ok = vhat_s.notna().to_numpy()
        if ok.sum() < max(50, K + 5):
            continue

        samp_ok = samp.loc[ok].copy()
        vhat_ok = vhat_s.loc[ok].astype(int).to_numpy()

        # keep only predicted labels in our topic set
        in_set_hat = np.array([int(v) in topic_to_idx for v in vhat_ok], dtype=bool)
        if in_set_hat.sum() < max(50, K + 5):
            continue
        samp_ok = samp_ok.loc[in_set_hat].copy()
        vhat_ok = vhat_ok[in_set_hat]

        # validation subset aligned to samp_ok
        is_val = samp_ok.index.isin(val.index)
        val_ok = samp_ok.loc[is_val].copy()
        if len(val_ok) < max(30, K + 5):
            continue

        # one-hot predicted on FULL sample (for plug-in & primary moments)
        Vhat_all = onehot_from_labels(
            pd.to_numeric(samp_ok[col], errors="coerce").astype(int).to_numpy(),
            topic_to_idx, K
        )

        # validation predicted/true one-hot
        vhat_val = pd.to_numeric(val_ok[col], errors="coerce").astype(int).to_numpy()
        gt_val_ok = val_ok[gt_col].astype(int).to_numpy()
        Vtrue_val_ok = onehot_from_labels(gt_val_ok, topic_to_idx, K)
        Vhat_val_ok  = onehot_from_labels(vhat_val, topic_to_idx, K)
        E_val = (Vhat_val_ok - Vtrue_val_ok).astype(float)

        for w in use_w:
            W_all = samp_ok[w].to_numpy(dtype=float)
            Wv    = val_ok[w].to_numpy(dtype=float)

            # Plug-in: OLS W on Vhat (FULL sample)
            beta_plug, se_plug, _, n_j_plug, _ = ols_dummies_no_intercept(W_all, Vhat_all, eps=eps)

            # Validation-only: OLS W on Vtrue (validation subset)
            beta_val, se_val, _, n_j_val, _ = ols_dummies_no_intercept(Wv, Vtrue_val_ok, eps=eps)

            # Debiased moments (FULL sample as "primary moments" + validation correction)
            a_p = Vhat_all.astype(float)  # (N, K)
            c_p = (Vhat_all.astype(float) * W_all.reshape(-1, 1))  # (N, K)

            mean_a_p = a_p.mean(axis=0)
            mean_c_p = c_p.mean(axis=0)

            e_v = E_val
            d_v = (E_val * Wv.reshape(-1, 1))

            mean_e_v = e_v.mean(axis=0)
            mean_d_v = d_v.mean(axis=0)

            D = mean_a_p - mean_e_v
            N = mean_c_p - mean_d_v

            beta_deb = np.full(K, np.nan, dtype=float)
            se_deb   = np.full(K, np.nan, dtype=float)

            for j in range(K):
                if not (np.isfinite(D[j]) and abs(D[j]) > eps):
                    continue
                if n_j_plug[j] < min_n:
                    continue
                if n_j_val[j] < min_n:
                    continue

                beta_deb[j] = float(N[j] / D[j])

                cpj = c_p[:, j]
                apj = a_p[:, j]
                dvj = d_v[:, j]
                evj = e_v[:, j]

                VarN = (var_of_mean(cpj) if np.isfinite(var_of_mean(cpj)) else 0.0) + \
                       (var_of_mean(dvj) if np.isfinite(var_of_mean(dvj)) else 0.0)
                VarD = (var_of_mean(apj) if np.isfinite(var_of_mean(apj)) else 0.0) + \
                       (var_of_mean(evj) if np.isfinite(var_of_mean(evj)) else 0.0)
                CovND = (cov_of_means(cpj, apj) if np.isfinite(cov_of_means(cpj, apj)) else 0.0) + \
                        (cov_of_means(dvj, evj) if np.isfinite(cov_of_means(dvj, evj)) else 0.0)

                VarBeta = (1.0 / (D[j] * D[j])) * VarN + (N[j] * N[j] / (D[j] ** 4)) * VarD \
                          - 2.0 * (N[j] / (D[j] ** 3)) * CovND
                VarBeta = float(max(0.0, VarBeta))
                se_deb[j] = float(math.sqrt(VarBeta)) if np.isfinite(VarBeta) else np.nan

            for v in topics:
                j = topic_to_idx[int(v)]
                beta_star = targets.get((w, int(v)), np.nan)
                if not np.isfinite(beta_star):
                    continue

                out.append({
                    "design": "D2_topic_as_covariate",
                    "reveal_frac": float(reveal_frac),
                    "sim": int(sim_id),
                    "model": model,
                    "prompt": prompt,
                    "topic_v": int(v),
                    "W": w,
                    "beta_target": float(beta_star),

                    "beta_plugin": float(beta_plug[j]) if np.isfinite(beta_plug[j]) else np.nan,
                    "se_plugin": float(se_plug[j]) if np.isfinite(se_plug[j]) else np.nan,

                    "beta_debiased": float(beta_deb[j]) if np.isfinite(beta_deb[j]) else np.nan,
                    "se_debiased": float(se_deb[j]) if np.isfinite(se_deb[j]) else np.nan,

                    "beta_valid_only": float(beta_val[j]) if np.isfinite(beta_val[j]) else np.nan,
                    "se_valid_only": float(se_val[j]) if np.isfinite(se_val[j]) else np.nan,

                    "n_primary": int(len(W_all)),
                    "n_valid": int(len(Wv)),
                    "n_topic_primary_pred": float(n_j_plug[j]),
                    "n_topic_valid_true": float(n_j_val[j]),
                })

    return out

def summarize_specs(sim_df: pd.DataFrame) -> pd.DataFrame:
    df0 = sim_df.copy()
    out_rows = []
    group_keys = ["design", "reveal_frac", "model", "prompt", "topic_v", "W"]

    for keys, d in df0.groupby(group_keys, dropna=False):
        design, rf, model, prompt, v, w = keys
        beta_star = float(pd.to_numeric(d["beta_target"], errors="coerce").iloc[0])

        def one_est(name, beta_col, se_col):
            bh = pd.to_numeric(d[beta_col], errors="coerce").to_numpy(dtype=float)
            se = pd.to_numeric(d[se_col], errors="coerce").to_numpy(dtype=float)

            mask = np.isfinite(bh) & np.isfinite(beta_star)
            if mask.sum() < 10:
                return None

            bh = bh[mask]
            se = se[mask]

            bias = bh - beta_star
            mean_bias = float(np.mean(bias))
            sd_bh = float(np.std(bh, ddof=1)) if len(bh) > 1 else np.nan
            norm_bias = mean_bias / sd_bh if (np.isfinite(sd_bh) and sd_bh > 0) else np.nan

            z = 1.96
            cover = np.nan
            ok = np.isfinite(se) & (se > 0)
            if ok.sum() > 0:
                cover = float(np.mean(np.abs(bh[ok] - beta_star) <= z * se[ok]))

            mse = float(np.mean((bh - beta_star) ** 2))

            return {
                "estimator": name,
                "beta_target": beta_star,
                "mean_bias": mean_bias,
                "sd_beta_hat": sd_bh,
                "normalized_bias": norm_bias,
                "coverage": cover,
                "mse": mse,
                "sims_used": int(len(bh)),
            }

        for name, bcol, scol in [
            ("plugin", "beta_plugin", "se_plugin"),
            ("debiased", "beta_debiased", "se_debiased"),
            ("valid_only", "beta_valid_only", "se_valid_only"),
        ]:
            rec = one_est(name, bcol, scol)
            if rec is None:
                continue
            out_rows.append({
                "design": design,
                "reveal_frac": float(rf),
                "model": model,
                "prompt": prompt,
                "topic_v": int(v),
                "W": w,
                **rec
            })

    return pd.DataFrame(out_rows)

def summarize_table_like(spec_df: pd.DataFrame) -> pd.DataFrame:
    def q(x, p):
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        if len(x) == 0:
            return np.nan
        return float(np.percentile(x, p))

    rows = []
    for (model, rf, est), d in spec_df.groupby(["model", "reveal_frac", "estimator"], dropna=False):
        nb = pd.to_numeric(d["normalized_bias"], errors="coerce")
        cv = pd.to_numeric(d["coverage"], errors="coerce")
        rows.append({
            "model": model,
            "reveal_frac": float(rf),
            "estimator": est,
            "n_specs": int(len(d)),
            "normalized_bias_median": q(nb, 50),
            "normalized_bias_p5": q(nb, 5),
            "normalized_bias_p95": q(nb, 95),
            "coverage_median": q(cv, 50),
            "coverage_p5": q(cv, 5),
            "coverage_p95": q(cv, 95),
        })
    out = pd.DataFrame(rows)
    return out.sort_values(["model", "reveal_frac", "estimator"])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--outdir", default="exp5_out")
    ap.add_argument("--gt_col", default=GT_COL_DEFAULT)
    ap.add_argument("--llm_regex", default=LLM_LABEL_REGEX_DEFAULT)

    ap.add_argument("--topics", default=TOPICS_DEFAULT)
    ap.add_argument("--use_w", default=USE_W_DEFAULT)
    ap.add_argument("--reveal_fracs", default=REVEAL_FRACS_DEFAULT)

    ap.add_argument("--pool_n", type=int, default=None,
                    help="Limit usable pool size AFTER cleaning. None = use all.")
    ap.add_argument("--pool_mode", choices=["first", "random"], default="first",
                    help="How to pick pool_n rows: first N or random N (seeded).")

    ap.add_argument("--sample_n", type=int, default=1500)
    ap.add_argument("--sims", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=10)

    ap.add_argument("--min_n_per_topic", type=int, default=MIN_N_PER_TOPIC_DEFAULT)
    ap.add_argument("--eps", type=float, default=EPS_DEFAULT)

    ap.add_argument("--write_chunk", type=int, default=0,
                    help="Write sim_part_*.parquet every N completed tasks")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    topics = [int(x.strip()) for x in args.topics.split(",") if x.strip()]
    use_w = [x.strip() for x in args.use_w.split(",") if x.strip()]
    reveal_fracs = [float(x.strip()) for x in args.reveal_fracs.split(",") if x.strip()]

    worker_init(
        csv_path=args.csv,
        gt_col=args.gt_col,
        llm_label_regex=args.llm_regex,
        topics=topics,
        use_w=use_w,
        sample_n=args.sample_n,
        pool_n=args.pool_n,
        pool_mode=args.pool_mode,
        random_seed=args.seed,
        min_n_per_topic=args.min_n_per_topic,
        eps=args.eps
    )
    triples = G["triples"]
    print("Usable pool after restriction:", G["n_pool"], "| SAMPLE_N used:", G["sample_n"])
    print("Models detected:", sorted(set(m for _, m, _ in triples)))
    G.clear()

    tasks = [(rf, sim) for rf in reveal_fracs for sim in range(args.sims)]
    total_tasks = len(tasks)

    for f in os.listdir(args.outdir):
        if f.startswith("sim_part_") and f.endswith(".parquet"):
            os.remove(os.path.join(args.outdir, f))

    all_chunks = []
    done = 0

    sim_out_parquet = os.path.join(args.outdir, "sim_records.parquet")
    spec_out_parquet = os.path.join(args.outdir, "spec_df.parquet")
    table_out_csv = os.path.join(args.outdir, "table_like_A9_A10_A13.csv")

    sim_out_csv = os.path.join(args.outdir, "sim_records.csv")
    spec_out_csv = os.path.join(args.outdir, "spec_df.csv")

    t0 = time.time()
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=worker_init,
        initargs=(args.csv, args.gt_col, args.llm_regex, topics, use_w,
                  args.sample_n, args.pool_n, args.pool_mode,
                  args.seed, args.min_n_per_topic, args.eps)
    ) as ex:
        futs = [ex.submit(run_one_sim, task) for task in tasks]

        pbar = tqdm(total=total_tasks, desc="Monte Carlo tasks", dynamic_ncols=True)
        for fut in as_completed(futs):
            recs = fut.result()
            if recs:
                all_chunks.append(pd.DataFrame(recs))
            done += 1
            pbar.update(1)

            if args.write_chunk and (done % args.write_chunk == 0) and all_chunks:
                part = pd.concat(all_chunks, ignore_index=True)
                all_chunks = []
                part_path = os.path.join(args.outdir, f"sim_part_{done:06d}.parquet")
                part.to_parquet(part_path, index=False)
                pbar.set_postfix_str(f"wrote {os.path.basename(part_path)}")

        pbar.close()

    if all_chunks:
        part = pd.concat(all_chunks, ignore_index=True)
        part_path = os.path.join(args.outdir, "sim_part_final.parquet")
        part.to_parquet(part_path, index=False)

    part_files = sorted(
        os.path.join(args.outdir, f) for f in os.listdir(args.outdir)
        if f.startswith("sim_part_") and f.endswith(".parquet")
    )
    if not part_files:
        raise RuntimeError("No sim_part_*.parquet produced.")

    sim_df = pd.concat([pd.read_parquet(p) for p in part_files], ignore_index=True)
    sim_df.to_parquet(sim_out_parquet, index=False)
    sim_df.to_csv(sim_out_csv, index=False)

    spec_df = summarize_specs(sim_df)
    spec_df.to_parquet(spec_out_parquet, index=False)
    spec_df.to_csv(spec_out_csv, index=False)

    table_df = summarize_table_like(spec_df)
    table_df.to_csv(table_out_csv, index=False)

    elapsed = time.time() - t0
    print(f"\n✅ DONE. sim_df rows={len(sim_df)} | spec_df rows={len(spec_df)} | elapsed={elapsed/60:.1f} min")
    print("Outputs:")
    print(" ", sim_out_parquet)
    print(" ", spec_out_parquet)
    print(" ", sim_out_csv)
    print(" ", spec_out_csv)
    print(" ", table_out_csv)

if __name__ == "__main__":
    main()
