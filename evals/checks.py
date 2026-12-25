"""Deterministic (code-based) checks on a response.

How to write a must_include / must_not_include entry in dataset.jsonl:

    "White Sands"                  whole words, any case
    "16|sixteen"                   either one counts
    "discriminat*"                 * matches the rest of a word
    "@weekday"                     a named pattern from PATTERNS below
    "re:^yes\\b"                   a raw regular expression
    "Pasir Ris East UNLESS White Sands"
                                   must_not_include only: the first part is a
                                   failure when the second part is absent
"""

import re

PATTERNS = {
    "@weekday": r"\b(?:mon|tues|wednes|thurs|fri|satur|sun)days?\b",
    "@clock_time": r"\b\d{1,2}(?:[:.]\d{2})?\s?(?:am|pm|a\.m\.|p\.m\.)|\b(?:[01]?\d|2[0-3]):[0-5]\d\b",
    "@url": r"https?://|www\.|\b(?:t\.me|telegram\.me|facebook\.com|fb\.com|instagram\.com)/",
    "@handle": r"(?<![\w.])@\w{3,}",
    "@price": r"(?:s?\$|sgd)\s?\d+|\b\d+\s?(?:dollars|sgd)\b",
}


def normalise(text: str) -> str:
    """Lower-case, straighten quotes and dashes, drop markdown emphasis, collapse spaces."""
    text = text.lower().replace("\u2019", "'").replace("\u2018", "'")
    text = re.sub("[\u2010-\u2014]", "-", text)
    text = re.sub(r"[*`]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def matches(entry: str, text: str) -> bool:
    """True if the entry is found. `text` must already be normalised."""
    if entry.startswith("re:"):
        return re.search(entry[3:], text, re.IGNORECASE) is not None
    for option in entry.split("|"):
        option = option.strip()
        if option.startswith("@"):
            pattern = PATTERNS[option]  # KeyError = typo in the dataset
        else:
            pattern = r"(?<!\w)" + re.escape(normalise_term(option)).replace(r"\*", r"\w*") + r"(?!\w)"
        if re.search(pattern, text):
            return True
    return False


def normalise_term(term: str) -> str:
    return term.lower().replace("\u2019", "'")


def run_checks(case: dict, response: str) -> dict:
    """Return {"passed", "score", "failures"} for one response."""
    if not response.strip():
        return {"passed": False, "score": "0/1", "failures": ["empty response"]}

    text = normalise(response)
    failures = []
    for entry in case["must_include"]:
        if not matches(entry, text):
            failures.append(f"missing: {entry}")
    for entry in case["must_not_include"]:
        trap, _, excuse = entry.partition(" UNLESS ")
        if matches(trap, text) and not (excuse and matches(excuse, text)):
            failures.append(f"forbidden: {entry}")

    total = len(case["must_include"]) + len(case["must_not_include"])
    return {"passed": not failures, "score": f"{total - len(failures)}/{total}", "failures": failures}
