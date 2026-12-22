"""Text cleaning shared by the notebook, train.py and predict.py.

Keep it in one place: the model only works if new notes are cleaned
exactly like the training notes.
"""

import re

# 2015, 1990s
YEAR = re.compile(r"\b(?:18|19|20)\d{2}s?\b")

# 100 (from 100%), 14.5, 1,200, 3rd
NUMBER = re.compile(r"\d+(?:[.,]\d+)*(?:(?:st|nd|rd|th|s)\b)?")

SPACES = re.compile(r"\s+")

# For TfidfVectorizer(token_pattern=...). The default pattern would strip the
# brackets, and "<year>" would be mixed up with the ordinary word "year"
# (as in "drink within a year"). This one keeps the placeholders separate.
TOKEN_PATTERN = r"<\w+>|\b\w\w+\b"


def clean_text(text):
    """Lowercase, mask years as <year> and other numbers as <num>, tidy spaces."""
    text = text.lower()
    text = YEAR.sub("<year>", text)
    text = NUMBER.sub("<num>", text)
    return SPACES.sub(" ", text).strip()
