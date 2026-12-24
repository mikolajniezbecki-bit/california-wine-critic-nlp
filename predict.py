"""API that scores a tasting note and shows which words drive the score.

Usage:
    uv run uvicorn predict:app --host 0.0.0.0 --port 9696
Then open http://localhost:9696/docs
"""

import os
import pickle
from pathlib import Path
from typing import Annotated

import numpy as np
import uvicorn
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StringConstraints

MODEL_PATH = Path(__file__).resolve().parent / "model.bin"

# Loaded once, when the service starts
with open(MODEL_PATH, "rb") as f_in:
    model = pickle.load(f_in)

pipeline = model["pipeline"]
tfidf = pipeline[0].named_transformers_["text"]
terms = tfidf.get_feature_names_out()
term_coefficients = pipeline[-1].coef_[: len(terms)]  # the text columns come first

TOP_WORDS = 5

# These words count in the prediction, but they explain nothing to the reader, so they are
# not listed. The stop word list of scikit-learn is no good here: it contains "thin" and "full".
FUNCTION_WORDS = {
    "an", "and", "are", "as", "at", "be", "been", "but", "by", "can", "do", "does", "for", "from",
    "had", "has", "have", "in", "into", "is", "it", "its", "of", "on", "or", "so", "than", "that",
    "the", "their", "them", "then", "there", "these", "they", "this", "those", "to", "was", "were",
    "which", "while", "who", "will", "with", "you", "your",
}


class TastingNote(BaseModel):
    description: Annotated[str, StringConstraints(strip_whitespace=True, min_length=20, max_length=1500)] = Field(
        description="The tasting note, in English")
    price: float = Field(ge=1, le=5000, allow_inf_nan=False, description="Price of the bottle in USD")
    variety: str = "Pinot Noir"
    region: str | None = Field(default=None, description="For example 'Sta. Rita Hills', see /metadata")
    critic: str | None = Field(default=None, description="One of the critics in /metadata. Empty = average critic")

    model_config = {"json_schema_extra": {"examples": [{
        "description": "Gorgeous and complex, with layers of black cherry, forest floor, cola and blood orange. "
                       "Silky tannins and vibrant acidity carry a long, mineral finish. "
                       "Should age beautifully for a decade.",
        "price": 65,
        "variety": "Pinot Noir",
        "region": "Sta. Rita Hills",
    }]}}


class Word(BaseModel):
    term: str
    contribution: float = Field(description="Points that the word adds to the prediction")


class Score(BaseModel):
    predicted_points: float
    critic_mode: str
    words_up: list[Word]
    words_down: list[Word]
    warnings: list[str]


app = FastAPI(title="Score my tasting note", description="What would a wine critic give this California wine?")


@app.exception_handler(RequestValidationError)
def invalid_input(request, error):
    """Explain what is wrong, without repeating the input: a price of NaN cannot be sent back as JSON."""
    details = [{key: problem[key] for key in ("loc", "msg", "type")} for problem in error.errors()]
    return JSONResponse(status_code=422, content={"detail": details})


def find_known(value, known):
    """Return the known spelling of a name, ignoring upper and lower case, or None."""
    spelling = {name.lower(): name for name in known}
    return spelling.get((value or "").strip().lower())


def explain(description):
    """Split the text part of the prediction into the contributions of single words."""
    row = tfidf.transform([description])
    contributions = sorted(
        (float(value * term_coefficients[i]), terms[i])
        for i, value in zip(row.indices, row.data)
        if terms[i] not in FUNCTION_WORDS
    )
    words = [Word(term=term, contribution=round(points, 2)) for points, term in contributions]
    words_down = [word for word in words if word.contribution < 0][:TOP_WORDS]
    words_up = [word for word in reversed(words) if word.contribution > 0][:TOP_WORDS]
    return words_up, words_down


def known_word_share(description):
    words = tfidf.build_analyzer()(description)
    return sum(word in tfidf.vocabulary_ for word in words) / max(len(words), 1)


@app.post("/predict")
def predict(note: TastingNote) -> Score:
    warnings = []

    variety = find_known(note.variety, model["known_varieties"])
    if variety is None:
        warnings.append(f"Unknown variety '{note.variety}': the prediction ignores it.")

    region = find_known(note.region, model["known_regions"])
    if region is None:
        reason = f"Unknown region '{note.region}'" if note.region else "No region given"
        warnings.append(f"{reason}: treated as 'other' (a rare California region).")
        region = "other"

    critic = find_known(note.critic, model["known_critics"])
    if critic is None and note.critic:
        warnings.append(f"Unknown critic '{note.critic}': the average critic is used.")

    if known_word_share(note.description) < 0.5:
        warnings.append("The model does not know most of these words. It has only seen English tasting notes.")

    # One named critic, or the weighted average of the three main critics
    weights = {critic: 1.0} if critic else model["critic_weights"]
    values = {
        "description": note.description,
        "variety": variety or note.variety,
        "region_1": region,
        "region_2": model["region_2_of"][region],
        "price": note.price,
    }
    rows = [[(values | {"critic": name})[feature] for feature in model["features"]] for name in weights]
    points = pipeline.predict(np.array(rows, dtype=object))
    average = float(np.average(points, weights=list(weights.values())))

    words_up, words_down = explain(note.description)
    return Score(
        predicted_points=round(min(max(average, 80), 100), 1),
        critic_mode=critic or "average critic",
        words_up=words_up,
        words_down=words_down,
        warnings=warnings,
    )


@app.get("/metadata")
def metadata():
    """The names that the model knows."""
    return {
        "varieties": model["known_varieties"],
        "regions": model["known_regions"],
        "critics": model["known_critics"],
    }


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 9696)))
