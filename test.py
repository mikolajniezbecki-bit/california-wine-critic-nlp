"""Send two example tasting notes to the running service and print the answers.

Usage:
    uv run python test.py                                    # local service
    uv run python test.py https://my-service.example/predict
The address can also be set in the environment variable SERVICE_URL.
"""

import os
import sys

import requests

DEFAULT_URL = "http://localhost:9696/predict"

# My own notes, not copied from the dataset
NOTES = {
    "Gorgeous and complex": {
        "description": "Gorgeous and complex, with layers of black cherry, forest floor, cola and blood orange. "
                       "Silky tannins and vibrant acidity carry a long, mineral finish. "
                       "Should age beautifully for a decade.",
        "price": 65,
        "variety": "Pinot Noir",
        "region": "Sta. Rita Hills",
    },
    "Simple and watery": {
        "description": "Simple and a bit watery, with light cherry candy flavors and a short finish. "
                       "Easy to drink now.",
        "price": 15,
        "variety": "Pinot Noir",
        "region": "California",
    },
}
CRITICS = [None, "Matt Kettmann"]  # None = average critic


def format_words(words):
    return ", ".join(f"{word['term']} {word['contribution']:+.2f}" for word in words) or "none"


def main():
    url = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("SERVICE_URL", DEFAULT_URL)
    print(f"Service: {url}")

    for name, note in NOTES.items():
        print(f"\n{name} (${note['price']}, {note['region']})")
        for critic in CRITICS:
            # A free cloud service may be asleep, and waking up can take a minute
            response = requests.post(url, json=note | {"critic": critic}, timeout=120)
            response.raise_for_status()
            answer = response.json()
            print(f"  {answer['predicted_points']:.1f} points ({answer['critic_mode']})")
        print(f"  words up:   {format_words(answer['words_up'])}")
        print(f"  words down: {format_words(answer['words_down'])}")
        for warning in answer["warnings"]:
            print(f"  warning: {warning}")


if __name__ == "__main__":
    try:
        main()
    except requests.RequestException as error:
        sys.exit(f"Request failed: {error}")
