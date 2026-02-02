# Replication of *Large Language Models: An Applied Econometric Framework* (Ludwig, Mullainathan, Rambachan)

This repository contains a lightweight replication pipeline for key empirical modules in the paper/appendix:

- **Training leakage / contamination checks** (text completion + embedding similarity)
- **Sensitivity of downstream inference to LLM + prompting choices** (t-stats across models/prompts)
- **Bias-correction with a small validation sample** (Monte Carlo design; plug-in vs debiased vs validation-only)

> **Security note (important before pushing to GitHub):**  
> Several notebooks contain placeholders (and sometimes example strings) for API keys. **Do not commit keys.**  
> Use environment variables (recommended) or a local `.env` file, and add it to `.gitignore`.

---

## Repository layout

### Notebooks (data labeling / API calls)

| File | What it replicates (paper) | What it does | Main outputs |
| --- | --- | --- | --- |
| `e1_headlines.ipynb` | **Section 3.2.1** training leakage (financial headlines completion); Appendix prompts/figures | Prompts an LLM (e.g., GPT-4o) to **complete 2019 news headlines from their first half**, with/without date restriction | `replication_results_headlines_latest_<shard>.csv` |
| `e1_headlines_embedding.ipynb` | Appendix embedding-distance table for headlines completion (cosine similarity / euclidean distance) | Builds embeddings for **original vs completed** headlines (e.g., `text-embedding-3-small`) and reports similarity vs a random-pair benchmark | `embedding_distances_*.csv`, `benchmark_distances.csv`, `embedding_summary_stats.csv` |
| `e2_bills.ipynb` | **Section 3.2.1** training leakage (Congress bills prediction + completion) | Prompts an LLM to (i) **predict passage** (House/Senate) and (ii) **complete bill descriptions** from partial text | `replication_results_bills_latest.csv` (+ milestone snapshots) |
| `e2_bills_embedding.ipynb` | Appendix embedding-distance table for bill completion | Embedding similarity for **original vs completed** bill descriptions, plus benchmark comparisons | `embedding_distances_*.csv`, `benchmark_distances.csv`, `embedding_summary_stats.csv` |
| `e3_headlines.ipynb` | **Figure 1 / Table 1** (variation in t-stats/estimates across LLMs & prompts on financial headlines) | Labels each headline as **positive / negative / neutral**, collects confidence/magnitude (depending on prompt), and saves per-(model,prompt) labels | `replication_results_headlines_sentiment_latest_<shard>.csv` |
| `e4_bills.ipynb` | **Figure 2 / Table 2** (+ Appendix Figure A8 / Table A8 variants) on Congressional legislation | Labels each bill description for its **policy topic**, across multiple (model,prompt) combinations | `replication_results_bills_topic_latest_<shard>.csv` |

### Scripts (Monte Carlo debiasing / plotting)

| File | What it replicates (paper) | What it does | Main outputs |
| --- | --- | --- | --- |
| `e5_run.py` | **Section 4.3** + Appendix C.2.2 / D.1–D.2 (Monte Carlo bias-correction) | Runs Monte Carlo sims for **plug-in**, **debiased**, and **validation-only** estimators under two designs: (D1) topic as outcome; (D2) topic as covariate | `spec_df.parquet` (simulation results) |
| `e5_plots.py` | Figures/Tables based on `spec_df.parquet` | Produces paper-style plots + summary tables, including varying validation shares | `Figure*.png`, `Table*.csv` |
| `e5_code_example.txt` | Convenience | Example terminal commands for `e5_run.py` and `e5_plots.py` | —   |

---

## Paper ↔ replication mapping (high level)

### A) Training leakage / contamination (Section 3.2.1)

- **Congress bills:** passage prediction + description completion (`e2_bills.ipynb`)
- **Financial headlines:** headline completion (`e1_headlines.ipynb`)
- **Embedding similarity checks:** `e2_bills_embedding.ipynb`, `e1_headlines_embedding.ipynb`

### B) Measurement error in inference (Section 4.2.1)

- **Financial headlines returns regression:** `e3_headlines.ipynb`
- **Congress bills topic regressions:** `e4_bills.ipynb`

### C) Bias correction with small validation set (Section 4.3 + Appendix C/D)

- **Monte Carlo debiasing pipeline:** `e5_run.py` + `e5_plots.py`
  - **Design D1 (topic as outcome)** corresponds to the main Monte Carlo setup behind **Figure 3 / Figure 4 / Table 3**.
  - **Design D2 (topic as covariate)** corresponds to Appendix **D.2** (e.g., **Table A9**, **Figure A9–A12**, and **Tables A10–A13** when varying the validation share).

---

## Data

This repo expects you to provide the underlying datasets locally (they are not included).

Typical filenames used in the notebooks/scripts:

- `headlines_2019_sample10k_split.csv` (financial headlines)
- `bill_1973_2016_sample10k_split.csv` (Congress bills)
- `bill_1973_2016_sample10k_split_with_sponsor_dw1.csv` (bills + sponsor covariates)

> The paper uses (i) a 10,000-bill sample from a Congressional bills dataset and (ii) a 10,000-headline sample from a large headline corpus, plus returns data merged from WRDS resources. See the paper/appendix for exact provenance and merging details.

---

## Environment & installation

Recommended: **Python 3.10+**.

Install common dependencies:

```bash
pip install -U pandas numpy tqdm matplotlib pyarrow fastparquet scikit-learn openai
```

> Notebooks may also install packages inside Colab cells (e.g., `pip install ...`).  
> For local runs, prefer installing once in a virtual environment.

---

## API keys & providers (Poe / Yinli / OpenAI-compatible)

Some notebooks support multiple providers (e.g., `poe` or `yinli` OpenAI-compatible endpoints).

**Do not hardcode keys.** Prefer environment variables:

```bash
# examples (adapt names to your notebooks)
export POE_API_KEY="..."
export YINLI_API_KEY="..."
export OPENAI_API_KEY="..."
```

If you use a `.env` file, add it to `.gitignore`:

```gitignore
.env
*.env
**/*apikey*
```

---

## How to run

### 1) Run notebooks (E1–E4)

Open the notebook in **Colab** or **Jupyter**, set:

- input CSV path(s)
- row range / shard settings
- provider & API key (via environment variable)
- output directory (local and/or Google Drive)

Then run cells in order.

### 2) Run Monte Carlo debiasing (E5) locally

**Step A — simulations**

```bash
python e5_run.py --csv "e2_3000.csv" --outdir "./exp5_out" --pool_n 3000 --pool_mode first --sample_n 3000 --sims 1000 --workers 10
```

**Step B — plots & tables**

```bash
python e5_plots.py --indir "./exp5_out" --outdir "./exp5_out"
```

#### Notes on E5 inputs

`e5_run.py` expects a CSV that already contains:

- a **ground-truth topic column** (default: `gt_pap_majortopic`)
- multiple **LLM-labeled topic columns** matching the pattern `<prompt>_category__<model>`  
  (example: `json_base_category__GPT-4o`)

---

## Output artifacts (E5)

`e5_plots.py` writes:

- **Main-text style outputs:** `Figure3_*.png`, `Figure4_*.png`, `Table3_*.csv`
- **Appendix-style outputs:** `FigureA6/A7/A9/A10/A11/A12_*.png`, `TableA9_*.csv`, `TableA10A13_*.csv`

All outputs are saved under `--outdir`.

---

## Reproducibility tips

- Fix random seeds where possible (E5 supports deterministic seeding).
- Keep a log of:
  - model names/versions
  - prompt text versions
  - API provider endpoints
  - date you ran the queries
- For cost control, run in shards and checkpoint frequently (the notebooks implement milestone saves).

---

## Citation

If you use this codebase, please cite the original paper and clearly label any deviations from its data, models, prompts, and sampling.
