# experiment5_plots.py (run after completing e5_run.py)
# Example of terminal code:
# python e5_plots.py --indir ".\exp5_out" --outdir ".\exp5_out"

import os, argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def qstats(x):
    x = np.asarray([v for v in x if np.isfinite(v)], dtype=float)
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    return (float(np.percentile(x, 50)), float(np.percentile(x, 5)), float(np.percentile(x, 95)))

def summary_table_like_paper(spec_df, design, model, estimator, reveal_fracs):
    rows = []
    for rf in reveal_fracs:
        d = spec_df[(spec_df["design"]==design) & (spec_df["model"]==model) &
                    (spec_df["estimator"]==estimator) & (spec_df["reveal_frac"]==rf)]
        nb = d["normalized_bias"].to_numpy(dtype=float)
        cv = d["coverage"].to_numpy(dtype=float)
        nb_med, nb_p5, nb_p95 = qstats(nb)
        cv_med, cv_p5, cv_p95 = qstats(cv)
        rows.append({
            "Validation Prop.": rf,
            "Normalized Bias (Median)": nb_med,
            "Normalized Bias (5%)": nb_p5,
            "Normalized Bias (95%)": nb_p95,
            "Coverage (Median)": cv_med,
            "Coverage (5%)": cv_p5,
            "Coverage (95%)": cv_p95,
            "N specs": int(len(d))
        })
    return pd.DataFrame(rows)

def boxplot_normalized_bias(spec_df, design, reveal_frac, title, outpath):
    d = spec_df[(spec_df["design"]==design) & (spec_df["reveal_frac"]==reveal_frac)]
    models = sorted(d["model"].unique())

    fig, axes = plt.subplots(1, len(models), figsize=(4.2*len(models), 4.2), sharey=True)
    if len(models)==1:
        axes = [axes]

    for ax, m in zip(axes, models):
        dm = d[d["model"]==m]
        plug = dm[dm["estimator"]=="plugin"]["normalized_bias"].to_numpy(dtype=float)
        deb  = dm[dm["estimator"]=="debiased"]["normalized_bias"].to_numpy(dtype=float)
        ax.boxplot([plug[np.isfinite(plug)], deb[np.isfinite(deb)]], labels=["Plug-in","Debiased"])
        ax.axhline(0, linewidth=1)
        ax.set_title(m)
        ax.grid(alpha=0.25)

    fig.suptitle(title)
    plt.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)

def cdf_mse_debiased_vs_valid(spec_df, design, reveal_frac, title, outpath):
    d = spec_df[(spec_df["design"]==design) & (spec_df["reveal_frac"]==reveal_frac)]
    models = sorted(d["model"].unique())

    fig, axes = plt.subplots(1, len(models), figsize=(4.2*len(models), 4.2), sharey=True)
    if len(models)==1:
        axes = [axes]

    for ax, m in zip(axes, models):
        dm = d[d["model"]==m]
        mse_deb = dm[dm["estimator"]=="debiased"]["mse"].to_numpy(dtype=float)
        mse_val = dm[dm["estimator"]=="valid_only"]["mse"].to_numpy(dtype=float)

        def plot_cdf(arr, label, ls="-"):
            arr = np.asarray([v for v in arr if np.isfinite(v)], dtype=float)
            if len(arr)==0:
                return
            xs = np.sort(arr)
            ys = np.arange(1, len(xs)+1) / len(xs)
            ax.plot(xs, ys, linestyle=ls, label=label)

        plot_cdf(mse_deb, "Debiased", ls="-")
        plot_cdf(mse_val, "Validation-only", ls="--")
        ax.set_title(m)
        ax.set_xlabel("Average MSE across sims")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    axes[0].set_ylabel("CDF")
    fig.suptitle(title)
    plt.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)

def lineplot_median_normbias_vs_reveal(spec_df, design, estimator, title, outpath):
    d = spec_df[(spec_df["design"]==design) & (spec_df["estimator"]==estimator)]
    models = sorted(d["model"].unique())

    plt.figure(figsize=(7.8, 4.6))
    for m in models:
        dm = d[d["model"]==m]
        xs, ys = [], []
        for rf in sorted(dm["reveal_frac"].unique()):
            nb = dm[dm["reveal_frac"]==rf]["normalized_bias"].to_numpy(dtype=float)
            med, _, _ = qstats(nb)
            xs.append(rf); ys.append(med)
        plt.plot(xs, ys, marker="o", label=m)
    plt.axhline(0, linewidth=1)
    plt.xlabel("Validation fraction (REVEAL_FRAC)")
    plt.ylabel("Median normalized bias (across specs)")
    plt.title(title)
    plt.grid(alpha=0.25)
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="exp5_out")
    ap.add_argument("--main_rf", type=float, default=0.05)
    ap.add_argument("--reveal_fracs", default="0.025,0.05,0.10,0.25,0.50")
    args = ap.parse_args()

    outdir = args.outdir
    os.makedirs(outdir, exist_ok=True)
    reveal_fracs = [float(x.strip()) for x in args.reveal_fracs.split(",") if x.strip()]

    spec_path = os.path.join(outdir, "spec_df.parquet")
    if not os.path.exists(spec_path):
        raise FileNotFoundError(f"Cannot find {spec_path}. Run experiment5_run.py first.")
    spec_df = pd.read_parquet(spec_path)

    MAIN_RF = args.main_rf

    # Figures
    boxplot_normalized_bias(spec_df, "D1_topic_as_outcome", MAIN_RF,
        "Figure 3 — Normalized bias (Plug-in vs Debiased), topic as outcome (D.1)",
        os.path.join(outdir, "Figure3_D1_box_normbias.png"))

    cdf_mse_debiased_vs_valid(spec_df, "D1_topic_as_outcome", MAIN_RF,
        f"Figure 4 — CDF of avg MSE: Debiased vs Validation-only (D.1) (reveal={MAIN_RF})",
        os.path.join(outdir, "Figure4_D1_cdf_mse.png"))

    lineplot_median_normbias_vs_reveal(spec_df, "D1_topic_as_outcome", "plugin",
        "Figure A6 (Plugin) — Median normalized bias vs validation fraction (D.1)",
        os.path.join(outdir, "FigureA6_D1_plugin_line.png"))
    lineplot_median_normbias_vs_reveal(spec_df, "D1_topic_as_outcome", "debiased",
        "Figure A6 (Debiased) — Median normalized bias vs validation fraction (D.1)",
        os.path.join(outdir, "FigureA6_D1_debiased_line.png"))

    for rf in reveal_fracs:
        cdf_mse_debiased_vs_valid(spec_df, "D1_topic_as_outcome", rf,
            f"Figure A7 — CDF of avg MSE: Debiased vs Validation-only (D.1) (reveal={rf})",
            os.path.join(outdir, f"FigureA7_D1_cdf_mse_reveal_{rf}.png"))

    boxplot_normalized_bias(spec_df, "D2_topic_as_covariate", MAIN_RF,
        "Figure A9 — Normalized bias (Plug-in vs Debiased), topic as covariate (D.2)",
        os.path.join(outdir, "FigureA9_D2_box_normbias.png"))

    cdf_mse_debiased_vs_valid(spec_df, "D2_topic_as_covariate", MAIN_RF,
        f"Figure A10 — CDF of avg MSE: Debiased vs Validation-only (D.2) (reveal={MAIN_RF})",
        os.path.join(outdir, "FigureA10_D2_cdf_mse.png"))

    lineplot_median_normbias_vs_reveal(spec_df, "D2_topic_as_covariate", "plugin",
        "Figure A11 (Plugin) — Median normalized bias vs validation fraction (D.2)",
        os.path.join(outdir, "FigureA11_D2_plugin_line.png"))
    lineplot_median_normbias_vs_reveal(spec_df, "D2_topic_as_covariate", "debiased",
        "Figure A11 (Debiased) — Median normalized bias vs validation fraction (D.2)",
        os.path.join(outdir, "FigureA11_D2_debiased_line.png"))

    for rf in reveal_fracs:
        cdf_mse_debiased_vs_valid(spec_df, "D2_topic_as_covariate", rf,
            f"Figure A12 — CDF of avg MSE: Debiased vs Validation-only (D.2) (reveal={rf})",
            os.path.join(outdir, f"FigureA12_D2_cdf_mse_reveal_{rf}.png"))

    # Tables (paper-like)
    models = sorted(spec_df["model"].unique())

    # Table 3 (D1, reveal=5%)
    blocks = []
    for m in models:
        t_plug = summary_table_like_paper(spec_df, "D1_topic_as_outcome", m, "plugin", [MAIN_RF])
        t_deb  = summary_table_like_paper(spec_df, "D1_topic_as_outcome", m, "debiased", [MAIN_RF])
        t_plug["Estimator"] = "Plug-in"; t_deb["Estimator"] = "Debiased"
        t_plug["Model"] = m; t_deb["Model"] = m
        blocks.append(pd.concat([t_plug, t_deb], ignore_index=True))
    pd.concat(blocks, ignore_index=True).to_csv(os.path.join(outdir, "Table3_D1_reveal_0.05.csv"), index=False)

    # A4-A7 (D1 varying reveal), A10-A13 (D2 varying reveal)
    for m in models:
        summary_table_like_paper(spec_df, "D1_topic_as_outcome", m, "plugin", reveal_fracs)\
            .to_csv(os.path.join(outdir, f"TableA4A7_D1_{m}_plugin.csv"), index=False)
        summary_table_like_paper(spec_df, "D1_topic_as_outcome", m, "debiased", reveal_fracs)\
            .to_csv(os.path.join(outdir, f"TableA4A7_D1_{m}_debiased.csv"), index=False)

        summary_table_like_paper(spec_df, "D2_topic_as_covariate", m, "plugin", reveal_fracs)\
            .to_csv(os.path.join(outdir, f"TableA10A13_D2_{m}_plugin.csv"), index=False)
        summary_table_like_paper(spec_df, "D2_topic_as_covariate", m, "debiased", reveal_fracs)\
            .to_csv(os.path.join(outdir, f"TableA10A13_D2_{m}_debiased.csv"), index=False)

    # Table A9 (D2, reveal=5%)
    blocks = []
    for m in models:
        t_plug = summary_table_like_paper(spec_df, "D2_topic_as_covariate", m, "plugin", [MAIN_RF])
        t_deb  = summary_table_like_paper(spec_df, "D2_topic_as_covariate", m, "debiased", [MAIN_RF])
        t_plug["Estimator"] = "Plug-in"; t_deb["Estimator"] = "Debiased"
        t_plug["Model"] = m; t_deb["Model"] = m
        blocks.append(pd.concat([t_plug, t_deb], ignore_index=True))
    pd.concat(blocks, ignore_index=True).to_csv(os.path.join(outdir, "TableA9_D2_reveal_0.05.csv"), index=False)

    print("✅ Plots & tables saved to:", outdir)

if __name__ == "__main__":
    main()
