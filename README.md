# What makes a California wine score 95?

[![Docker test](https://github.com/mikolajniezbecki-bit/california-wine-critic-nlp/actions/workflows/docker.yml/badge.svg)](https://github.com/mikolajniezbecki-bit/california-wine-critic-nlp/actions/workflows/docker.yml)
[![Reproducibility](https://github.com/mikolajniezbecki-bit/california-wine-critic-nlp/actions/workflows/reproduce.yml/badge.svg)](https://github.com/mikolajniezbecki-bit/california-wine-critic-nlp/actions/workflows/reproduce.yml)

A model that reads a wine tasting note, predicts the critic's score and shows **which words push the score
up and which pull it down**. Capstone 1 project for [ML Zoomcamp](https://github.com/DataTalksClub/machine-learning-zoomcamp) 2026.

**Try it:** <https://california-wine-critic.onrender.com/docs>
(free hosting: if the service is asleep, the first request takes about a minute)

```mermaid
flowchart LR
    A["Tasting note<br/>+ price, variety, region"] --> B["Text cleaning"]
    B --> C["TF-IDF, one-hot,<br/>log price"]
    C --> D["Ridge regression"]
    D --> E["FastAPI in Docker<br/>on Render"]
    E --> F["Score<br/>+ words behind it"]
```

<details>
<summary><b>For reviewers: where to find each criterion</b></summary>

| Criterion | Where |
|---|---|
| Problem description | [The problem](#the-problem) |
| EDA | [EDA highlights](#eda-highlights), [`notebook.ipynb`](notebook.ipynb) section 3 |
| Model training | [Modeling](#modeling), [`notebook.ipynb`](notebook.ipynb) sections 5–9 (linear and tree-based models, both tuned) |
| Notebook exported to a script | [`train.py`](train.py) |
| Reproducibility | [How to run it](#how-to-run-it), [`download_data.py`](download_data.py), [automatic check](.github/workflows/reproduce.yml) |
| Model deployment | [`predict.py`](predict.py) (FastAPI) |
| Dependencies and environment | [`pyproject.toml`](pyproject.toml), [`uv.lock`](uv.lock), [Install](#1-install) |
| Containerization | [`Dockerfile`](Dockerfile), [Docker](#4-docker) |
| Cloud deployment | [`render.yaml`](render.yaml), [Cloud deployment](#cloud-deployment) with the address and screenshots |

</details>

## The problem

Wine critics publish a score (Wine Enthusiast uses 80–100 points) together with a short tasting note. Shoppers,
shops and wine students see the score, but rarely ask what in the critic's language goes with a 95 instead of an 88.
And when one region gets higher scores than another, is it the region, or the critic who covers it?

**What the model does.** It gets a tasting note, the price, the variety and the region (optionally also the critic),
and predicts the score. This is a regression problem, measured with RMSE in points.

**How it is used**

1. **An API for wine students and enthusiasts.** You paste your own note and learn that it "reads like a 91-point
   review", with the words that made the difference. This helps to practise the vocabulary of critics, and to put a
   number on notes that come without a score.
2. **A tool for research.** The fitted model shows how critics write about California wine, with Pinot Noir as a case study.

**Why the critic's own note is not leakage here.** The same person writes the note and gives the score, at the same
time. If the goal were to predict the score *before* anyone tastes the wine, using the note would be leakage. The goal
here is different: to model the relationship between language and score, and to score *new* notes. So the model learns
how critics write, not how good the wine is.

## Dataset

*Wine Reviews*: about 130 thousand reviews from Wine Enthusiast, collected in November 2017 by Zack Thoutt and published on
[Kaggle](https://www.kaggle.com/datasets/zynicide/wine-reviews) under the licence
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

The file has 53 MB and is not in the repository. [`download_data.py`](download_data.py) downloads it from the
[TidyTuesday copy](https://github.com/rfordatascience/tidytuesday/tree/main/data/2019/2019-05-28) (no Kaggle account
needed) and checks its md5.

**Columns used:** `description`, `points` (the target), `price`, `variety`, `region_1`, `region_2`, `taster_name`,
and `title` to read the vintage.

**Preparation**

- 9,983 exact duplicates are removed. Otherwise the same review could be in the training and in the test data.
- Only California is kept, and 131 reviews without a usable price are dropped. This leaves **33,525 reviews**.
- Regions with fewer than 30 reviews are grouped as "other".
- **Years and numbers in the text are masked** (`<year>`, `<num>`). Critics mostly give a drinking window
  ("best after 2020") to wines worth keeping, so without masking the model could use years as a hidden code for a high score.

## EDA highlights

The full analysis is in [`notebook.ipynb`](notebook.ipynb), section 3.

**Scores.** The mean is 88.6 points and only 2.3% of the reviews reach 95. Wines below 80 points are not published, so the left side is cut off.

![Distribution of the scores](images/score_distribution.png)

**Price.** On a logarithmic scale the relationship is close to a straight line. When the price doubles, the score is about 2.2 points higher.

![Price and score](images/price_vs_score.png)

**Words.** High-scoring notes talk about complexity, vineyards and ageing, low-scoring notes use plain descriptions (*sweet*, *simple*, *little*).
Not every word means the same to every critic, see the [research findings](#research-findings).

![Word clouds for high and low scores](images/word_clouds.png)

Two warnings for everything that follows:

- **Length:** critics write more about better wines. The number of words alone has a correlation of 0.68 with the score.
- **Critics:** 45.5% of the California reviews are unsigned, and each of the three main critics covers mostly their own regions.
  The map below shows this, and it is the starting point of the second research question.

<img src="images/paper/fig4_region_critic_heatmap.png" alt="California reviews by region and critic" width="420">

## Modeling

The data is split at random into 60% training, 20% validation and 20% test. All choices were made on the validation data,
and the test data was used once, at the end.

| Model | Best parameters | RMSE | MAE | R² |
|---|---|---|---|---|
| Mean score | | 3.335 | 2.792 | −0.001 |
| Price only (linear regression) | | 2.742 | 2.222 | 0.324 |
| Price and categories, no text (Ridge) | | 2.521 | 2.020 | 0.428 |
| XGBoost | `eta=0.1`, `max_depth=4`, `min_child_weight=30`, 1,881 rounds | 1.600 | 1.265 | 0.770 |
| **Ridge** | `alpha=0.3`, `min_df=20`, single words | **1.570** | **1.238** | **0.778** |

*Results on the validation data.*

**What was tuned**

- **Ridge:** `alpha` from 0.1 to 30, single words or also pairs of words, `min_df` from 3 to 30, `max_features`.
- **XGBoost:** `eta` 0.05 / 0.1 / 0.3, `max_depth` 4 / 6 / 8, `min_child_weight` 1 / 10 / 30 / 100, with early stopping.

**Why Ridge.** The rule was set in advance: use Ridge unless XGBoost is better by more than 0.10 RMSE. XGBoost was slightly
worse, needed much more time, and is harder to explain. In Ridge every word has one weight, and the API shows these weights to the user.

**Is the result stable?**

- 5-fold cross-validation: RMSE 1.572 ± 0.009.
- Wineries that the model has never seen: 1.600, compared with 1.581 for random splits of the same size. So it has learned the language, not the names of the producers.
- Without a critic, the API averages the predictions for the three main critics. This is less accurate: RMSE 1.674, and the scores
  are 0.34 points too high on average, because the unsigned reviews in the data have lower scores. (A model trained without the
  critic reaches 1.574, but the API does not use it.)

**Final model on the test data: RMSE 1.551, MAE 1.229, R² 0.775.** 81% of the predictions are within 2 points of the real score.
The model is too careful at both ends: wines with 95 points and more are predicted 1.6 points too low on average.

![Predicted and actual scores](images/predicted_vs_actual.png)

## Research findings

These results describe what goes together in the reviews. They do not show causes. The effects of words, regions and critics are
measured at the same price and vintage (and the same variety, when all wines are used). Details are in the notebook, section 10.

### 1. What language goes with high scores, and do the critics agree?

![Style words by critic](images/paper/fig8_style_words_by_critic.png)

- **All three main critics agree** on general praise (*complex*, *delicious*, *impressive*), *elegant* and *silky* (up), and on
  *simple*, *rustic* and *sweet* (down).
- **The varieties share most of this language, but not all of it.** In separate models for Cabernet Sauvignon, Chardonnay and Pinot Noir,
  the word weights have a correlation of 0.61 between two varieties, compared with 0.65 between two halves of the same variety.
  The difference is small, but larger than chance.
- **Some words belong to one critic.** Of the three, only Virginie Boone scores wines higher with *minerality* and lower with *oak*. Matt Kettmann uses
  *minerality* even more often, without any clear effect, and Jim Gordon never does.
- **On some words they disagree.** *Ripe* goes with lower scores for Boone and higher scores for Gordon.
- When the price doubles, the score is 2.3 points higher. Next to the text, only 1.0 of these points is left, because the words
  already show most of it.

### 2. How much of the "region effect" is the critic effect?

<img src="images/paper/fig5_region_effects_with_without_critic.png" alt="Region effects compared with Sonoma" width="420">

- **Central Coast and Sonoma:** without the critic, the Central Coast scores 0.7 points **higher**. With the critic it is 0.4 points
  **lower**, and in the unsigned reviews 0.5 points lower.
- **Napa and Sonoma**, in Boone's reviews only: the average score is the same (89.7). At the same variety, price and vintage, Napa is
  0.3 points lower.
- **A hidden confounder:** in the regions that both cover, Gordon seems to give 1.4 points more than Boone. But 54% of Boone's
  reviews there are of vintages up to 2011, which score lower (Gordon: 8%). With the vintage in the model the difference is only 0.5 points, and it is no longer clear.

### 3. What do scores say, and not say, about quality?

- The text alone explains 74% of the variance of the scores, the price alone 32%.
- The model recognises only one in four of the wines with 95 points and more. What makes these notes special is often a rare word or a whole sentence.
- The same wine, reviewed twice by the same critic, gets scores that differ by 1.8 points on average (only 37 pairs). Small differences between scores mean little.

### Case study: Pinot Noir

<img src="images/paper/fig10_pinot_region_effects.png" alt="Pinot Noir: region effects without and with the critic" width="420">

- Without the critic, the four appellations covered by Kettmann score 0.8 to 1.6 points higher than Russian River Valley. With the critic no clear difference is left.
- Comparisons within one critic are safer: Boone gives Carneros 1.1 points less than Russian River Valley.
- They are not always safe. In Anderson Valley, Boone tasted the vintages up to 2012 and Gordon mostly the later ones. Only 12 reviews can be compared at the same vintage.

### What the data cannot separate

- **The Central Coast from Matt Kettmann**, who wrote 92% of its signed reviews. Only 327 of 5,802 reviews separate the region from the critic,
  and about half of these are Boone's reviews from a single place, Livermore Valley. So nobody can say from this data whether the Central Coast scores higher than Sonoma.
- **The critic from the vintage and the date of the tasting.** The critics covered the same regions in different years, and the date of the review is not in the data.
- **The score from the quality of the wine.** The data does not say whether the wines were tasted blind, or what consumers think of them.

## Project structure

```
├── notebook.ipynb        # preparation, EDA, models, research analysis
├── download_data.py      # downloads the dataset and checks its md5
├── wine_text.py          # text cleaning, shared by the notebook, training and API
├── train.py              # trains the final model and saves model.bin
├── model.bin             # the trained model (0.1 MB)
├── predict.py            # the API (FastAPI)
├── test.py               # sends two example notes to a running service
├── tests/test_api.py     # automatic tests (pytest)
├── pyproject.toml, uv.lock, .python-version
├── Dockerfile, .dockerignore
├── render.yaml           # cloud deployment
├── deploy/README.md      # deployment guide, step by step
├── .github/workflows/    # automatic checks: Docker and reproducibility
└── images/               # charts and screenshots, images/paper/ has the figures for the paper
```

## How to run it

### 1. Install

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). It installs the right Python version (3.12)
and creates the virtual environment in `.venv`:

```bash
git clone https://github.com/mikolajniezbecki-bit/california-wine-critic-nlp.git
cd california-wine-critic-nlp
uv sync
```

`uv run` uses this environment automatically. If you prefer to activate it:

```bash
source .venv/bin/activate      # Linux, macOS
.venv\Scripts\activate         # Windows
```

### 2. Data, notebook and training

```bash
uv run python download_data.py    # 53 MB, saved in data/
uv run python train.py            # a few seconds, saves model.bin
uv run jupyter lab notebook.ipynb
```

To execute the whole notebook without opening it (about 7 minutes on a laptop with 16 threads, longer on small machines):

```bash
uv run jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
```

### 3. API and tests

`model.bin` is in the repository, so the API also works without training.

```bash
uv run uvicorn predict:app --host 0.0.0.0 --port 9696
```

Open <http://localhost:9696/docs>, or send two example notes from a second terminal:

```bash
uv run python test.py
uv run pytest
```

### 4. Docker

```bash
docker build -t wine-critic .
docker run -it --rm -p 9696:9696 wine-critic
```

The container listens on port 9696, or on the port in the environment variable `PORT`. `uv run python test.py` works with it too.

## API

| Endpoint | What it does |
|---|---|
| `POST /predict` | Scores a tasting note |
| `GET /metadata` | Lists the varieties, regions and critics that the model knows |
| `GET /health` | Answers `{"status": "ok"}` |
| `GET /docs` | Interactive documentation |

**Input of `/predict`**

| Field | Required | Description |
|---|---|---|
| `description` | yes | The tasting note in English, 20–1,500 characters |
| `price` | yes | Price in USD, 1–5,000 |
| `variety` | no | Default: `Pinot Noir` |
| `region` | no | For example `Sta. Rita Hills`. Unknown regions are treated as "other", with a warning |
| `critic` | no | `Virginie Boone`, `Matt Kettmann` or `Jim Gordon`. Default: "average critic", the mean of the three, weighted by their number of reviews (a little less accurate, see [Modeling](#modeling)) |

```bash
curl -X POST https://california-wine-critic.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"description": "Simple and a bit watery, with light cherry candy flavors and a short finish. Easy to drink now.",
       "price": 15, "variety": "Pinot Noir", "region": "California"}'
```

```json
{
  "predicted_points": 81.5,
  "critic_mode": "average critic",
  "words_up": [
    {"term": "candy", "contribution": 0.5},
    {"term": "now", "contribution": 0.25},
    {"term": "cherry", "contribution": 0.24},
    {"term": "easy", "contribution": 0.17},
    {"term": "drink", "contribution": 0.14}
  ],
  "words_down": [
    {"term": "watery", "contribution": -0.59},
    {"term": "short", "contribution": -0.41},
    {"term": "simple", "contribution": -0.31},
    {"term": "bit", "contribution": -0.13},
    {"term": "flavors", "contribution": -0.04}
  ],
  "warnings": []
}
```

`contribution` is the number of points that a word adds to the prediction. Almost every word adds a little
(+0.2 on average), so a small plus is not really praise.

**What `<year>` means.** The model does not see years. Before scoring, every year in the note becomes `<year>`, and every other number `<num>`.
So `<year>` in `words_up` means "a year or a drinking window is mentioned". It **raises the score**, whatever the year is, because critics
give drinking windows mostly to wines worth keeping. With "Drink 2026–2030." at the end, the note above gets 83.1 points instead of 81.5.

## Cloud deployment

The API runs on the free plan of [Render](https://render.com): **<https://california-wine-critic.onrender.com/docs>**.
(The address without `/docs` answers 404, because the API has no start page.)
Render builds the `Dockerfile` as described in [`render.yaml`](render.yaml). The step-by-step guide is in
[`deploy/README.md`](deploy/README.md).

After 15 minutes without traffic the service falls asleep, and the first request after that takes about a minute.
It will be deleted after the peer reviews, so here is the evidence that it works:

`test.py` against the public address:

![test.py and the deployed service](images/deploy_test_py.png)

The interactive documentation, with an answer from the deployed service:

![Documentation page of the deployed service](images/deploy_docs.png)

## Limitations and next steps

**Limitations**

- The data comes from one magazine and was collected in 2017. Only wines with at least 80 points are included, and prices are in US dollars.
- Almost half of the California reviews are unsigned, and three critics wrote 99% of the others.
- The model counts words. It does not understand negation ("no apparent crispness") or rare, creative praise.
- Personal notes are written differently from critics' notes, so the score for your own note is only a rough guide.

**Next steps**

- Try sentence embeddings, which could understand negation and rare words. Pairs of words did not help.
- Add reviews from other publications, to separate the critic from the region, and the date of each review.
- Collect notes written by students, and check how the scores fit them.

## Acknowledgements

- [DataTalks.Club](https://datatalks.club) for the free ML Zoomcamp course.
- Wine Enthusiast and its critics for the reviews, Zack Thoutt for the
  [Kaggle dataset](https://www.kaggle.com/datasets/zynicide/wine-reviews) (CC BY-NC-SA 4.0), and
  [TidyTuesday](https://github.com/rfordatascience/tidytuesday) for the copy that can be downloaded without an account.

Author: Mikołaj Niezbecki
