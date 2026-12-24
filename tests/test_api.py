"""Tests of the API. They need model.bin and run without a server: uv run pytest"""

import json

import pytest
from fastapi.testclient import TestClient

from predict import app, model

client = TestClient(app)

GOOD_NOTE = {
    "description": "Gorgeous and complex, with layers of black cherry, forest floor, cola and blood orange. "
                   "Silky tannins and vibrant acidity carry a long, mineral finish. "
                   "Should age beautifully for a decade.",
    "price": 65,
    "variety": "Pinot Noir",
    "region": "Sta. Rita Hills",
}
WEAK_NOTE = {
    "description": "Simple and a bit watery, with light cherry candy flavors and a short finish. Easy to drink now.",
    "price": 15,
    "variety": "Pinot Noir",
    "region": "California",
}


def predict(note, **changes):
    response = client.post("/predict", json=note | changes)
    assert response.status_code == 200, response.text
    return response.json()


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_metadata():
    data = client.get("/metadata").json()
    assert "Pinot Noir" in data["varieties"]
    assert "Sta. Rita Hills" in data["regions"]
    assert "Matt Kettmann" in data["critics"]


@pytest.mark.parametrize("note", [GOOD_NOTE, WEAK_NOTE])
def test_valid_note(note):
    answer = predict(note)
    assert 80 <= answer["predicted_points"] <= 100
    assert answer["critic_mode"] == "average critic"
    assert answer["warnings"] == []


def test_words_explain_the_score():
    words_up = predict(GOOD_NOTE)["words_up"]
    words_down = predict(WEAK_NOTE)["words_down"]
    assert "gorgeous" in [word["term"] for word in words_up]
    assert "simple" in [word["term"] for word in words_down]
    assert len(words_up) == 5
    assert all(word["contribution"] > 0 for word in words_up)
    assert all(word["contribution"] < 0 for word in words_down)


def test_good_note_scores_clearly_higher():
    assert predict(GOOD_NOTE)["predicted_points"] > predict(WEAK_NOTE)["predicted_points"] + 5


def test_average_critic_is_the_weighted_mean():
    single = {critic: predict(GOOD_NOTE, critic=critic)["predicted_points"] for critic in model["critic_weights"]}
    expected = sum(single[critic] * weight for critic, weight in model["critic_weights"].items())
    assert predict(GOOD_NOTE)["predicted_points"] == pytest.approx(expected, abs=0.1)


def test_named_critic():
    assert predict(GOOD_NOTE, critic="matt kettmann")["critic_mode"] == "Matt Kettmann"


@pytest.mark.parametrize("changes, text", [
    ({"region": "Atlantis"}, "Unknown region 'Atlantis'"),
    ({"region": None}, "No region given"),
    ({"variety": "Mystery Grape"}, "Unknown variety 'Mystery Grape'"),
    ({"critic": "Somebody Else"}, "Unknown critic 'Somebody Else'"),
    ({"description": "Bardzo dobre wino z nutami dojrzałej wiśni i wanilii."}, "does not know most of these words"),
])
def test_warnings(changes, text):
    warnings = predict(GOOD_NOTE, **changes)["warnings"]
    assert len(warnings) == 1
    assert text in warnings[0]


@pytest.mark.parametrize("changes", [
    {"description": "Too short."},
    {"description": " " * 30},
    {"description": "long " * 400},
    {"price": 0},
    {"price": 10_000},
    {"price": "a lot"},
])
def test_invalid_input(changes):
    assert client.post("/predict", json=GOOD_NOTE | changes).status_code == 422


def test_price_is_not_a_number():
    body = json.dumps(GOOD_NOTE | {"price": float("nan")})  # sends NaN, which is not valid JSON
    assert client.post("/predict", content=body, headers={"Content-Type": "application/json"}).status_code == 422


def test_missing_price():
    note = {key: value for key, value in GOOD_NOTE.items() if key != "price"}
    assert client.post("/predict", json=note).status_code == 422
