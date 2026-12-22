# SPEC — What Makes a California Wine Score 95? (ML Zoomcamp 2026 Capstone)

> **How to use this file with Claude Code**
> Put this file in the root of a new, empty GitHub repo as `SPEC.md`, then start with:
> *"Read SPEC.md. Implement Phase 1 only, then stop and summarize what you did and what I should check."*
> Continue phase by phase (§15). Section 0 lists the decisions; change them here before starting if needed.

**Author:** Mikołaj Niezbecki · **Course:** DataTalks.Club ML Zoomcamp 2026, Capstone 1
**Deadlines:** submission Mon 4 Jan 2027, 23:00 · peer reviews (3 projects) by Mon 11 Jan 2027 · fallback: Capstone 2, Mon 18 Jan 2027
**Second use:** the notebook's research section and figures feed my Capstone California Level 4 paper *"What Makes a California Pinot Noir Score 95? What a Machine Learning Model Reveals About Critics' Language"* (1,000–2,000 words, due end of January 2027).

---

## 0. Decisions (defaults — confirm or change before Phase 1)

| # | Decision | Default | Alternative |
|---|----------|---------|-------------|
| D1 | Repository name | `california-wine-critic-nlp` | any descriptive name |
| D2 | Training scope | **All California reviews** (≈33.5k), variety as a feature; **California Pinot Noir** (6.4k) is the analysis slice for the research questions | Pinot-only model (smaller, more Pinot-specific language) — also trained once in the notebook for comparison |
| D3 | Target and metric | Regression on `points` (80–100). Primary metric **RMSE**; also MAE and R² | — |
| D4 | Years and numbers in the review text | **Mask** 4-digit years as `<year>` and other numbers as `<num>` before vectorising (drinking windows like "drink 2020–2028" only appear for age-worthy wines, so years act as a hidden score signal). Show the with/without comparison in the notebook | Keep raw numbers |
| D5 | Critic (`taster_name`) | **Feature in training**, missing → `"unknown"`. In the API the critic is optional; default = **"average critic"** (prediction averaged over Virginie Boone, Matt Kettmann and Jim Gordon, weighted by their number of California reviews) | Drop the critic entirely |
| D6 | Final model | **Ridge** (TF-IDF + one-hot + log price) **unless** the best tree model beats it by more than 0.10 RMSE on validation — Ridge gives word-level explanations for the API and the paper | Deploy whichever is best, explain with SHAP |
| D7 | Price | Required feature (`log1p(price)`); drop the ~130 California rows without a price (0.4%) | Impute + missing flag |
| D8 | Region granularity | `region_1` with rare values (< 30 reviews) grouped as `"other"`, plus `region_2` (9 values) | `region_2` only |
| D9 | Cloud deployment | **A free option, chosen in Phase 6** from the shortlist in §13 (my Azure trial has ended — no Azure) | — |
| D10 | Python / env | 3.12 pinned in `.python-version`, **uv**; Docker base image must match | 3.13 |
| D11 | Language of repo content | English | — |

---

## 1. Goal and grading

End-to-end ML project scoring the maximum **16 points** on the official rubric (course repo, `projects/README.md`):

| Criterion | Max | Full points | Where |
|-----------|-----|-------------|-------|
| Problem description | 2 | README explains the problem with enough context, and how the solution is used | `README.md` §Problem |
| EDA | 2 | Ranges, missing values, target analysis, feature importance. **For texts: frequent words, word clouds, etc.** | `notebook.ipynb` §3 |
| Model training | 3 | Multiple models (linear **and** tree-based) **and** tuned parameters | `notebook.ipynb` §5–§8 |
| Exporting notebook to script | 1 | Training logic in a separate script | `train.py` |
| Reproducibility | 1 | Notebook and script re-run without errors; dataset committed **or clear download instructions** | `download_data.py`, README |
| Model deployment | 1 | Served by a web framework | `predict.py` (FastAPI) |
| Dependency & environment management | 2 | Dependency file + virtual env; README explains install/activate | `pyproject.toml`, `uv.lock` |
| Containerization | 2 | Dockerfile + README build/run instructions | `Dockerfile`, README |
| Cloud deployment | 2 | Deployment code + URL or screenshot/video of testing it (a **local** Kubernetes cluster also counts) | `deploy/`, `images/` |

**Course rules on cheating** (projects/README.md): (1) taking somebody else's notebooks/projects, fully or partly; (2) **re-using your midterm project in the capstone**. Consequences:
- This dataset is one of the most popular on Kaggle, with many public notebooks. **Do not copy code or text from them.**
- Do not copy files from my midterm repo (`red-wine-quality-qc`). The same *tooling patterns* (uv, FastAPI, Docker) are fine, but every file is written fresh for this project, and the problem, data and model are new.

---

## 2. Problem framing (README and notebook §1)

**Context.** Wine critics publish a score (Wine Enthusiast: 80–100) together with a short tasting note. Consumers, retailers and wine students see the score, but rarely ask *what in the critic's language* goes with a 95 instead of an 88 — or how much of a "region effect" is really the effect of *who* tasted the wine.

**What the model does.** Given a tasting note plus price, variety and region (optionally the critic), it predicts the critic's score and shows **which words push the score up and which pull it down**.

**How it is used.**
1. **API "Score my tasting note":** a wine student or enthusiast pastes their own tasting note and gets back "this reads like a 91-point review", with the words that drove the estimate. Useful for practising the critics' vocabulary (e.g. for wine courses) and for putting a number on notes that come without a score.
2. **Research:** the fitted model is a lens on critics' language for California wine, with a focus on Pinot Noir (§9).

**Why using the critic's own note is not leakage here** (say this explicitly in README — reviewers will ask). The note is written by the same critic who gives the score, so it would be leakage if the goal were to predict the score *before tasting*. That is not the goal: the goal is to model the relationship between language and score, and to score *new* notes. Note that the model learns the critic's way of writing, not the wine's quality.

---

## 3. Data

**Source.** *Wine Reviews* (Kaggle, `zynicide/wine-reviews`, file `winemag-data-130k-v2.csv`), ~130k reviews scraped from Wine Enthusiast in November 2017. Licence per Kaggle: CC BY-NC-SA 4.0 — verify on the Kaggle page and add attribution in README.

**Download** (no Kaggle account needed — the TidyTuesday mirror of the same file):
`https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/data/2019/2019-05-28/winemag-data-130k-v2.csv`
(52,908,706 bytes, md5 `9b7c2ad48ec2fe6a531cfe88a235f947`). **Do not commit the CSV** (GitHub warns above 50 MB). Provide `download_data.py` that downloads it to `data/`, checks the md5, and is called by README instructions; `data/` is git-ignored. Mention the Kaggle URL as the original source.

**Columns:** `country, description, designation, points, price, province, region_1, region_2, taster_name, taster_twitter_handle, title, variety, winery` (+ unnamed index column).

**Known facts** (verified on this file — use as sanity checks; the notebook must compute them itself):
- 129,971 rows; **9,983 exact duplicate rows** → 119,988 after `drop_duplicates()`.
- California (`province == "California"`): **33,656 reviews**; price missing 130 (0.4%); `region_1` always filled; **critic missing in 45.5%**.
- California points: 80–100, mean 88.62, SD 3.31; 757 reviews ≥ 95 (2.2%). Only wines scoring ≥ 80 are published, so the target is truncated.
- Price: $4–$2,013, median $33 → use `log1p(price)`.
- 194 varieties; top: Pinot Noir 6,418 · Cabernet Sauvignon 5,328 · Chardonnay 4,784 · Zinfandel 2,458.
- `region_1`: 180 values; `region_2`: 9 values (Central Coast 10,233 · Sonoma 8,390 · Napa 6,369 …).
- Critics in California: unsigned 15,324 · Virginie Boone 8,703 · Matt Kettmann 5,728 · Jim Gordon 3,762 · others < 120.
- Review length: median 40 words; **correlation between length and points = 0.68** (critics write more about wines they score higher) — must be addressed (§6, §9).
- 9.8% of California descriptions contain a 4-digit year; their mean score is 91.4 vs 88.3 without (→ D4).
- Vintage can be parsed from `title` (missing 1.7%, range 1985–2016).
- **California Pinot Noir: 6,418 reviews**, mean 89.74, 249 scored ≥ 95, critic missing 42.6%. Top `region_1`: Russian River Valley 1,350 · Sonoma Coast 898 · Sta. Rita Hills 607 · Santa Lucia Highlands 453 · Anderson Valley 401 · Carneros 385 · Santa Maria Valley 318.
- **Region ≈ critic for Pinot** (signed reviews): Russian River Valley — Boone 726, Gordon 17; Sonoma Coast — Boone 479, Gordon 32; Carneros — Boone 161; Sta. Rita Hills — Kettmann 372, Boone 8; Santa Lucia Highlands — Kettmann 243; Santa Maria Valley — Kettmann 174; Santa Cruz Mountains — Kettmann 131. **Overlap exists** in Anderson Valley (Gordon 230, Boone 60) and, thinly, Sonoma Coast (Boone 479, Gordon 32).
- Mean Pinot score by critic: Kettmann 91.11 · Boone 90.20 · Gordon 90.06 · unsigned 88.69. By `region_2`: Sonoma 90.01 vs Central Coast 89.96.
- An earlier quick test (no year masking, random 80/20 split, California): RMSE — predict the mean 3.3 · price only 2.7 · text only (TF-IDF + Ridge) 1.7 · text + price 1.6. Reproduce properly; don't copy.

**Limitations** (README + paper): a 2017 snapshot of one publication; scores ≥ 80 only; US retail prices; almost half the California reviews are unsigned; three critics cover most of the state, each mostly in their own regions; critics' notes are written differently from consumers' notes, so API scores for personal notes are indicative only.

---

## 4. Repository structure

```
california-wine-critic-nlp/
├── README.md
├── SPEC.md
├── download_data.py         # downloads + md5-checks the CSV into data/
├── data/                    # git-ignored
├── notebook.ipynb           # prep, EDA, models, research analysis (outputs saved!)
├── wine_text.py             # shared text cleaning (used by notebook, train.py, predict.py)
├── train.py                 # trains the final pipeline, saves model.bin
├── predict.py               # FastAPI service
├── test.py                  # sends example requests to local or cloud service
├── tests/test_api.py        # pytest + FastAPI TestClient
├── model.bin                # committed if < 50 MB (otherwise reduce vocabulary, see §7)
├── pyproject.toml · uv.lock · .python-version
├── Dockerfile · .dockerignore
├── deploy/                  # config + README for the chosen free platform (§13)
├── images/                  # EDA + deployment screenshots for README
│   └── paper/               # figures exported for the Capstone California paper
└── .gitignore
```

## 5. Environment

- **uv**. Main dependencies (serving only): `fastapi`, `uvicorn`, `pydantic`, `scikit-learn`, `numpy`, `scipy`. (`xgboost` only if D6 ends up choosing it.)
- Dependency group `dev`: `pandas`, `matplotlib`, `seaborn`, `wordcloud`, `statsmodels`, `xgboost`, `jupyter`, `requests`, `pytest`, `httpx`.
- `uv.lock` committed; Docker uses `uv sync --locked --no-dev`, so the pickle loads with the same library versions.
- Dev environment: GitHub Codespaces. The machine is small — keep any single notebook cell under ~5 minutes (use `n_jobs=-1`, `tree_method="hist"`, early stopping).

---

## 6. `notebook.ipynb` — structure

Course style: numbered sections, a short markdown explanation before each step, `random_state=1` everywhere, a 1–3 sentence **"Takeaway"** after each section. Key figures saved to `images/` (README) and `images/paper/` (paper, §10).

1. **Problem description** (short version of §2, including the leakage note).
2. **Data loading and preparation.**
   - Download via `download_data.py`; load; drop the index column and `taster_twitter_handle`.
   - Duplicates: count, show an example, drop.
   - Filter California; drop rows without price; `critic = taster_name.fillna("unknown")`.
   - Parse `vintage` from `title` (EDA only, not a model feature by default).
   - Group rare `region_1` (< 30) into `"other"`; keep `region_2`.
   - Text cleaning in `wine_text.py`: lowercase, mask years → `<year>`, other numbers → `<num>`; **demonstrate D4** (top-coefficient words with vs without masking).
3. **EDA.**
   - Ranges, missing values, value counts (varieties, regions, critics).
   - Target: histogram of points (note the 80 floor), points by variety (top 8), by `region_2`, by critic.
   - Price: log-price distribution; scatter/hexbin log-price vs points with trend line.
   - **Text EDA (rubric):** review length distribution and length vs points (the 0.68 correlation); most frequent words overall; **frequent words for ≥ 95 vs ≤ 85 reviews** (bar charts) and **two word clouds** (≥ 95 vs ≤ 85).
   - Critics × regions: heatmap of review counts for California Pinot (`region_1` × critic) — the basis for RQ2.
4. **Validation framework.** Random split 60/20/20 (`train_test_split` twice, `random_state=1`). Robustness check later: `GroupShuffleSplit` by `winery` (does the model generalise to unseen wineries?).
5. **Baselines.** Predict the train mean; price-only linear regression.
6. **Ridge (linear).** `ColumnTransformer`: `TfidfVectorizer(preprocessor=wine_text.clean_text, sublinear_tf=True)` on the description + `OneHotEncoder(handle_unknown="ignore")` on variety, region_1, region_2, critic + `log1p(price)`. Tune: `alpha` ∈ {0.3, 1, 3, 10, 30}, `ngram_range` ∈ {(1,1), (1,2)}, `min_df` ∈ {3, 5, 10}, `max_features` ∈ {None, 50k}. Variants to report: **with vs without critic**; **with vs without a review-length feature** (log word count) — how much of "language" is just "how much the critic wrote"?
7. **XGBoost (tree-based).** Same sparse matrix. `tree_method="hist"`, early stopping on validation; tune `eta` ∈ {0.3, 0.1, 0.05} → `max_depth` ∈ {4, 6, 8} → `min_child_weight` ∈ {1, 10, 30}. Plot train vs validation RMSE per iteration (course style).
8. **Model comparison.** Table: best params, validation RMSE/MAE/R², training time. 5-fold CV on full_train for the tuned Ridge (and XGBoost if runtime allows; otherwise 3-fold, stated). Apply D6. Winery-grouped split as a robustness check.
9. **Final model on test** (once): RMSE, MAE, R²; predicted vs actual plot; error by score band (expect under-prediction of 95+ — "regression to the mean"); 10 largest misses with short commentary.
10. **Research analysis** (§9) — RQ1, RQ2, RQ3.
11. **Summary**: final model, metrics, key findings, limitations, list of exported paper figures.

---

## 7. `wine_text.py` and `train.py`

- `wine_text.py`: `clean_text(s: str) -> str` (lowercase, mask years and numbers, normalise whitespace). Imported by the notebook, `train.py` and `predict.py`. **It must be copied into the Docker image**, because the pickled pipeline references it.
- `train.py` (course style, plain script): download data if missing → clean (same steps as the notebook) → split full_train/test with the same seed → fit the final pipeline on full_train → print test RMSE/MAE/R² → save.
- Hyperparameters hard-coded at the top with a comment pointing to the notebook section where they were chosen.
- Save `model.bin` (pickle) as a dict: `pipeline`, `model_name`, `critic_weights` (for the "average critic"), `known_varieties`, `known_regions`, `known_critics`, `metrics`, `trained_at`, library versions.
- If `model.bin` > 50 MB: raise `min_df` / set `max_features` until it fits, and note the RMSE cost.
- Runtime target: < 3 minutes.

## 8. `predict.py` (FastAPI)

- Loads `model.bin` once at startup. Port **9696**.
- `POST /predict` — request (Pydantic):
  - `description: str` (20–1,500 characters)
  - `price: float` (1–5,000, USD)
  - `variety: str = "Pinot Noir"`
  - `region: str | None` (a `region_1` value; unknown → treated as `"other"`, and the response says so)
  - `critic: str | None` (one of the known critics; `None` → "average critic")
- Response: `predicted_points` (1 decimal, clipped to 80–100), `critic_mode`, `words_up` and `words_down` (top 5 each: term + contribution in points; for Ridge = TF-IDF value × coefficient), `warnings` (e.g. unknown region).
- `GET /metadata` (known varieties, regions, critics) and `GET /health`.
- Example payloads for README / `test.py` / tests (my own notes, not copied from the dataset):

```json
{"description": "Gorgeous and complex, with layers of black cherry, forest floor, cola and blood orange. Silky tannins and vibrant acidity carry a long, mineral finish. Should age beautifully for a decade.",
 "price": 65, "variety": "Pinot Noir", "region": "Sta. Rita Hills"}

{"description": "Simple and a bit watery, with light cherry candy flavors and a short finish. Easy to drink now.",
 "price": 15, "variety": "Pinot Noir", "region": "California"}
```

## 9. Research analysis (notebook §10 — feeds the paper)

**RQ1 — What language and features go with high scores for California Pinot Noir?**
- Top 20 words/bigrams pushing the score up and down (final model coefficients), and their average contribution **within California Pinot reviews**.
- Pinot-only Ridge for comparison: which terms are Pinot-specific vs generic praise ("complex", "gorgeous", "elegant") and criticism ("simple", "watery")?
- Distinctive vocabulary per top region (Russian River Valley, Sonoma Coast, Sta. Rita Hills, Santa Lucia Highlands, Anderson Valley): terms over-represented vs the rest of California Pinot (difference in mean TF-IDF or log-odds).
- Price effect: points per doubling of price; style signals (e.g. oak/ripeness words) as far as the coefficients show them.
- Length effect: results with vs without the length feature.

**RQ2 — How much of the "region effect" is the critic effect?**
- Heatmap `region_1` × critic (counts) for California Pinot.
- OLS (`statsmodels`) on signed California Pinot reviews: `points ~ C(region_1) + log_price` vs `points ~ C(region_1) + C(critic) + log_price`. Coefficient plot of region effects with 95% CIs, before vs after adding the critic.
- **Within-critic comparisons:** Boone across Russian River Valley / Sonoma Coast / Carneros / Anderson Valley; Kettmann across Sta. Rita Hills / Santa Lucia Highlands / Santa Maria Valley / Santa Cruz Mountains.
- **Overlap regions** where two critics reviewed the same region (Anderson Valley: Gordon vs Boone; Sonoma Coast: Boone vs Gordon, small n — flag it).
- Unsigned reviews (≈ 43% of Pinot): how they differ; sensitivity check on signed reviews only.
- Conclude explicitly **what can and cannot be separated** with this data (e.g. Sonoma vs Central Coast Pinot is largely Boone vs Kettmann).

**RQ3 — What scores do and do not say about quality?** (quantitative support for the paper's discussion)
- Share of explained variance by block: price only, critic only, region only, text only, all together (validation R²).
- Score compression: how the model treats 95+ wines; examples of large misses.
- What is missing from the data: no blind-tasting information, no consumer ratings, one publication, one time period.

## 10. Figures for the paper (`images/paper/`)

Export at 300 dpi, readable when printed at half an A4 page width, one consistent style (wine-red palette, large fonts, short titles, axis labels with units):
1. `fig1_score_distribution.png` — points for California and California Pinot.
2. `fig2_price_vs_score.png` — log price vs points.
3. `fig3_words_up_down_pinot.png` — top words pushing scores up/down for California Pinot.
4. `fig4_region_critic_heatmap.png` — region × critic counts.
5. `fig5_region_effects_with_without_critic.png` — coefficient plot (RQ2).
6. `fig6_length_vs_score.png` — review length vs points.
7. `fig7_predicted_vs_actual.png` — final model on test.

## 11. `test.py` and `tests/`

- `test.py`: URL from CLI argument or `SERVICE_URL`, default `http://localhost:9696/predict`; sends both example payloads (once with the average critic, once with a named critic) and prints score + top words in a readable way.
- `tests/test_api.py`: `/health` 200; valid payload → points in 80–100 and non-empty word lists; description shorter than 20 characters → 422; unknown region → 200 with a warning.

## 12. Docker

Course workshop pattern: `python:3.12-slim-bookworm`, uv copied from `ghcr.io/astral-sh/uv` (pin a version), `uv sync --locked --no-dev`, copy `predict.py`, `wine_text.py`, `model.bin`, expose 9696, start with `uvicorn predict:app --host 0.0.0.0 --port ${PORT:-9696}` (shell form, so the variable expands — see §13). `.dockerignore`: `.venv`, `data/`, `notebook.ipynb`, `images/`, `.git`, `tests/`.

## 13. Cloud deployment (free options — Claude Code proposes, I confirm)

No Azure (my trial has ended). It must cost nothing. In Phase 6, **re-check each option's current terms** (free tiers changed a lot in 2026), propose one with a short reason, and wait for my OK before writing anything. Shortlist as of 22 Dec 2026:

| Option | Free terms (Dec 2026) | Card needed? | Notes for this project |
|--------|------------------------|--------------|------------------------|
| **Render** — free web service, builds from the repo's Dockerfile | 512 MB RAM, 0.1 CPU; 750 instance-hours per workspace per month; spins down after 15 min without traffic, ~1 min to wake | No | Simplest public URL (`*.onrender.com`). **Check the container fits in 512 MB** (`docker stats` locally) — keep the TF-IDF vocabulary small if needed. Note the cold start in README. |
| **Fly.io** — Free plan (introduced Nov 2026) | $5 of usage per month, enough for a `shared-cpu-1x` Machine running all month | Check | Same tool as the course's deployment workshop (`fly.toml`, `fly deploy`). Confirm that the Free plan is open to new accounts and whether it needs a card. |
| **Google Cloud Run** | Always-free tier: 2M requests, 180k vCPU-seconds, 360k GiB-seconds per month; scales to zero | Yes (billing account) | Generous and robust, but needs a billing account; set a budget alert. |
| **Local Kubernetes (kind)** in Codespaces | Free, no account | No | Rubric gives 2 points for deployment code to a **local** cluster plus a screenshot/video of testing it. Matches course module 10. Good fallback if the others don't work out. |

Not free for new accounts any more — don't use: Hugging Face Docker Spaces (Docker/Gradio compute Spaces now need a paid plan), Koyeb (free plan withdrawn for new users in 2026).

Whichever is chosen:
- The container reads the port from the `PORT` environment variable with **9696 as the default** (Render and Cloud Run inject their own port), e.g. `uvicorn predict:app --host 0.0.0.0 --port ${PORT:-9696}`.
- `deploy/README.md` (+ `render.yaml` / `fly.toml` / k8s manifests as needed): exact steps, checked against the provider's current docs or CLI `--help` (don't guess flags); how to get the URL; how to call it with `test.py`; **teardown** after peer review (11 Jan). I run anything that needs my account.
- Evidence for reviewers (a free URL may be asleep or gone later): screenshots of `test.py` against the deployed service and of `/docs`, in `images/` and README. Mention a possible cold start ("first request can take up to a minute").

## 14. README.md

1. Title + one-line summary; small Mermaid diagram (tasting note → model → FastAPI → score + words).
2. Problem description (§2), including **"Why the critic's note is not leakage here"**.
3. Dataset: source, licence + attribution, download instructions, columns used, cleaning (duplicates, masking), limitations.
4. EDA highlights (score distribution, price vs score, frequent words / word clouds, region × critic heatmap).
5. Modeling: models, tuning ranges, comparison table, CV, final model and why (D6), test metrics.
6. **Research findings** (RQ1–RQ3, 3–5 bullets each, with 2–3 of the paper figures).
7. Project structure; how to run locally (`uv sync`, `uv run python download_data.py`, notebook, `train.py`, serve, `test.py`, `pytest`); Docker; cloud deployment (URL + screenshots); API reference (request/response JSON, curl).
8. Limitations and next steps; acknowledgements (ML Zoomcamp, Wine Enthusiast / Kaggle dataset).

All numbers in README must come from executed notebook output — never invented.

## 15. Working rules for Claude Code

- **Work in phases and stop after each one** with a short summary and what I should check:
  1. Scaffold: structure, `pyproject.toml`, `uv.lock`, `.python-version`, `.gitignore`, `download_data.py` (verify md5).
  2. Notebook §1–§4 (prep, text cleaning, EDA incl. text EDA, validation framework).
  3. Notebook §5–§9 (baselines, Ridge, XGBoost, comparison, final test evaluation).
  4. Notebook §10–§11 (research analysis RQ1–RQ3, paper figures).
  5. `wine_text.py`, `train.py`, `predict.py`, `test.py`, `tests/`.
  6. Docker + cloud deployment (§13: compare the options, propose one, wait for my OK, then write the config and `deploy/README.md`).
  7. README + fresh-clone reproducibility check.
- I'm learning: explain non-obvious choices in markdown cells and summaries (why mask years, why Ridge, why the critic matters, what "not identifiable" means).
- Keep it simple and course-style: no MLflow, no config frameworks, no class hierarchies.
- Fixed seeds. Never fabricate results. Before finishing, re-run the notebook top to bottom (`uv run jupyter nbconvert --to notebook --execute --inplace notebook.ipynb`) and keep outputs saved.
- Don't copy from public Kaggle notebooks on this dataset or from my midterm repo (§1).
- Commit after each phase with a descriptive message.

## 16. Definition of done

On a fresh clone in Codespaces:
- [ ] `uv sync` works; `uv run python download_data.py` downloads the file and the md5 matches.
- [ ] Notebook re-executes without errors; outputs saved; paper figures in `images/paper/`.
- [ ] `uv run python train.py` creates `model.bin` (< 50 MB) and prints test metrics matching the notebook.
- [ ] `uv run pytest` passes.
- [ ] `docker build` + `docker run` work; `test.py` gives a clearly higher score for the "gorgeous and complex" note than for the "simple and watery" one.
- [ ] The deployed service (free cloud URL, or local kind cluster) answers `test.py`; screenshots embedded in README.
- [ ] README covers every rubric line in §1; all numbers match the notebook.
- [ ] Commit hash submitted by 4 Jan 23:00; 3 peer reviews done by 11 Jan.

## 17. Schedule (evenings, around the holidays)

| Day | Work |
|-----|------|
| Wed 23 Dec | Phase 1 |
| Sun 27 Dec | Phase 2 |
| Mon 28 – Tue 29 Dec | Phase 3 |
| Wed 30 Dec | Phase 4 |
| 31 Dec – 1 Jan | break |
| Sat 2 Jan | Phases 5–6 |
| Sun 3 Jan | Phase 7 + fresh-clone check |
| Mon 4 Jan | buffer; submit by 23:00 |
| by Mon 11 Jan | 3 peer reviews (skipping them fails the project) |
| by end of Jan | Capstone California paper, using `images/paper/` and §10 findings |

If Phase 3 slips past 30 Dec, move the target to Capstone 2 (18 Jan) instead of cutting the research section.
