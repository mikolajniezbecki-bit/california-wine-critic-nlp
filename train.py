"""Train the final model and save it to model.bin.

The steps are the same as in notebook.ipynb (sections 2, 4 and 9),
so the test metrics printed at the end are the same too.

Usage:
    uv run python train.py
"""

import pickle
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from download_data import download_data
from wine_text import TOKEN_PATTERN, clean_text

# Parameters, chosen in notebook.ipynb
SEED = 1  # section 4: the same split as in the notebook
MIN_REGION_REVIEWS = 30  # section 2.4: rarer regions become "other"
MIN_DF = 20  # section 6.2: ignore words used in fewer reviews
ALPHA = 0.3  # section 6.2: strength of the Ridge penalty

# The "average critic" of the API is a mix of these three. They wrote 99% of the
# signed California reviews. The others have too few reviews to learn from.
MAIN_CRITICS = ["Virginie Boone", "Matt Kettmann", "Jim Gordon"]

# The order of the columns matters: the pipeline finds them by position.
# With column names, the API would need pandas only to pass a single row.
FEATURES = ["description", "variety", "region_1", "region_2", "critic", "price"]

MODEL_PATH = Path(__file__).resolve().parent / "model.bin"


def load_reviews():
    """Load the California reviews and clean them as in section 2 of the notebook."""
    df = pd.read_csv(download_data(), index_col=0)
    df = df.drop(columns="taster_twitter_handle").drop_duplicates()
    df = df[df.province == "California"].copy()

    df["critic"] = df.taster_name.fillna("unknown")
    df["region_2"] = df.region_2.fillna("unknown")

    # One price is a typing error: it repeats the vintage (2013)
    vintage = df.title.str.extract(r"\b(19\d{2}|20\d{2})\b")[0].astype(float)
    df.loc[df.price == vintage, "price"] = np.nan
    df = df[df.price.notna()].copy()

    region_counts = df.region_1.value_counts()
    common_regions = region_counts[region_counts >= MIN_REGION_REVIEWS].index
    df["region_1"] = df.region_1.where(df.region_1.isin(common_regions), "other")
    return df


def to_matrix(df):
    return df[FEATURES].to_numpy(dtype=object)


def make_model():
    tfidf = TfidfVectorizer(
        preprocessor=clean_text, token_pattern=TOKEN_PATTERN, sublinear_tf=True, min_df=MIN_DF
    )
    log_price = FunctionTransformer(np.log1p, validate=True, feature_names_out="one-to-one")
    features = ColumnTransformer([
        ("text", tfidf, FEATURES.index("description")),
        ("category", OneHotEncoder(handle_unknown="ignore"),
         [FEATURES.index(name) for name in ["variety", "region_1", "region_2", "critic"]]),
        ("number", log_price, [FEATURES.index("price")]),
    ])
    return make_pipeline(features, Ridge(alpha=ALPHA))


def main():
    df = load_reviews()
    df_full_train, df_test = train_test_split(df, test_size=0.2, random_state=SEED)
    print(f"Reviews: {len(df_full_train):,} for training, {len(df_test):,} for testing")

    pipeline = make_model()
    pipeline.fit(to_matrix(df_full_train), df_full_train.points)

    predicted = pipeline.predict(to_matrix(df_test))
    metrics = {
        "rmse": float(root_mean_squared_error(df_test.points, predicted)),
        "mae": float(mean_absolute_error(df_test.points, predicted)),
        "r2": float(r2_score(df_test.points, predicted)),
    }
    print(f"Test RMSE {metrics['rmse']:.3f}, MAE {metrics['mae']:.3f}, R2 {metrics['r2']:.3f}")

    critic_share = df[df.critic.isin(MAIN_CRITICS)].critic.value_counts(normalize=True)

    model = {
        "pipeline": pipeline,
        "model_name": f"Ridge(alpha={ALPHA}) on TF-IDF, categories and log price",
        "features": FEATURES,
        "critic_weights": {critic: float(critic_share[critic]) for critic in MAIN_CRITICS},
        "known_varieties": sorted(df_full_train.variety.unique()),
        "known_regions": sorted(set(df.region_1) - {"other"}),
        "known_critics": MAIN_CRITICS,
        # The API only asks for region_1. The broad area almost always follows from it.
        "region_2_of": df.groupby("region_1").region_2.agg(lambda values: values.mode()[0]).to_dict(),
        "metrics": metrics,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
        },
    }
    with open(MODEL_PATH, "wb") as f_out:
        pickle.dump(model, f_out)
    print(f"Saved {MODEL_PATH.name} ({MODEL_PATH.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
