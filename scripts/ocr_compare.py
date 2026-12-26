"""Score page or answer JSON maps by stable ID, including missing items and insertions."""
import argparse
import json
import re
import unicodedata
from pathlib import Path


def distance(a, b):
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(previous[j]+1, row[-1]+1, previous[j-1]+(x != y)))
        previous = row
    return previous[-1]


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def compare(expected, observed):
    if not all(isinstance(v, dict) and all(isinstance(x, str) for x in v.values())
               for v in (expected, observed)):
        raise ValueError("Supply objects mapping sample IDs to strings")
    if not expected or not any(normalize(x) for x in expected.values()):
        raise ValueError("At least one nonempty reference is required")
    rows = {}
    totals = dict(characters=0, words=0, character_edits=0, word_edits=0)
    for key in sorted(expected.keys() | observed.keys()):
        ref, hyp = (normalize(v.get(key, "")) for v in (expected, observed))
        values = dict(characters=len(ref), words=len(ref.split()),
                      character_edits=distance(ref, hyp), word_edits=distance(ref.split(), hyp.split()))
        for field, n in values.items():
            totals[field] += n
        rows[key] = dict(**values, exact=ref == hyp and key in expected and key in observed,
                         missing=key not in observed, unexpected=key not in expected,
                         numbers_match=re.findall(r"\d+", ref) == re.findall(r"\d+", hyp))
    return dict(**totals, cer=totals["character_edits"]/totals["characters"],
                wer=totals["word_edits"]/totals["words"], samples=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("prediction", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(json.loads(args.reference.read_text(encoding="utf8")),
                             json.loads(args.prediction.read_text(encoding="utf8"))), indent=2))
