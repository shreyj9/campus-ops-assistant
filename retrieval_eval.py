import json
import math
from pathlib import Path

import numpy as np

from app import STOP_WORDS, TOKEN, demo_embedding, lexical_score

ROOT = Path(__file__).parent

DOCS = json.loads((ROOT / "data/policies.json").read_text())

CASES = [
    # Synthetic equipment policies
    ("standard loan duration", "How long can I keep borrowed equipment?", "P-01"),
    ("extension approval", "Who approves an extension on an equipment loan?", "P-01"),
    ("maintenance checkout", "Can equipment under maintenance be checked out?", "P-02"),
    ("report equipment failure", "How should I report broken lab equipment?", "P-02"),
    ("after hours approval", "What approval do I need to enter after 8 PM?", "P-03"),
    ("after hours notice", "How early should I request after-hours access?", "P-03"),
    ("event reservation", "How far ahead should equipment be reserved for an event?", "P-04"),
    ("damaged event equipment", "Who should I contact if event equipment is damaged?", "P-04"),
    ("3d printer orientation", "Do I need training before using the 3D printer?", "P-05"),
    ("first 3d print", "What should I do for my first print session?", "P-05"),
    ("late return notice", "Who should I tell if I cannot return an item on time?", "P-06"),

    # Official Georgia Tech sources
    ("fall finals dates", "When are Georgia Tech Fall 2026 final exams?", "GT-REG-01"),
    ("reading period", "When does the Fall 2026 reading period begin at Georgia Tech?", "GT-REG-01"),
    ("final grades", "When are Fall 2026 final grades available online?", "GT-REG-01"),

    ("main library address", "Where is the Georgia Tech Main Library?", "GT-LIB-01"),
    ("clough address", "Where is Clough Undergraduate Learning Commons?", "GT-LIB-01"),
    ("library hours", "Is the Georgia Tech Main Library generally open 24 hours?", "GT-LIB-01"),

    ("visitor weekday access", "What hours can non-GT visitors enter the library on weekdays?", "GT-LIB-02"),

    ("student center information desk", "Can the Student Center help me with lost and found?", "GT-SC-01"),
    ("student center normal hours", "What are the normal John Lewis Student Center building hours?", "GT-SC-02"),
]


def semantic_rank(query):
    q = np.array(demo_embedding(query))
    scored = []

    for doc in DOCS:
        vector = np.array(
            demo_embedding(f"{doc['title']} {doc['text']}")
        )
        score = float(vector @ q)
        scored.append((score, doc["id"]))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [doc_id for _, doc_id in scored]


def hybrid_rank(query):
    q = np.array(demo_embedding(query))
    scored = []

    for doc in DOCS:
        content = f"{doc['title']} {doc['text']}"

        vector = np.array(demo_embedding(content))
        semantic = float(vector @ q)

        lexical = lexical_score(query, content)

        # Matches current local retrieval weighting.
        hybrid = 0.65 * semantic + 0.35 * lexical

        scored.append((hybrid, doc["id"]))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [doc_id for _, doc_id in scored]


def metrics(rank_function):
    rows = []

    recall_1 = 0
    recall_3 = 0
    reciprocal_ranks = []

    for name, query, expected in CASES:
        ranking = rank_function(query)

        rank = (
            ranking.index(expected) + 1
            if expected in ranking
            else None
        )

        hit_1 = rank == 1
        hit_3 = rank is not None and rank <= 3

        recall_1 += int(hit_1)
        recall_3 += int(hit_3)
        reciprocal_ranks.append(1 / rank if rank else 0)

        rows.append({
            "case": name,
            "query": query,
            "expected": expected,
            "rank": rank,
            "top3": ranking[:3],
        })

    n = len(CASES)

    return {
        "queries": n,
        "recall_at_1": round(recall_1 / n, 4),
        "recall_at_3": round(recall_3 / n, 4),
        "mrr": round(sum(reciprocal_ranks) / n, 4),
        "cases": rows,
    }


semantic = metrics(semantic_rank)
hybrid = metrics(hybrid_rank)

result = {
    "semantic_only": semantic,
    "hybrid": hybrid,
    "delta": {
        "recall_at_1": round(
            hybrid["recall_at_1"] - semantic["recall_at_1"], 4
        ),
        "recall_at_3": round(
            hybrid["recall_at_3"] - semantic["recall_at_3"], 4
        ),
        "mrr": round(
            hybrid["mrr"] - semantic["mrr"], 4
        ),
    },
}

(ROOT / "retrieval-evaluation.json").write_text(
    json.dumps(result, indent=2) + "\n"
)

print("===== SEMANTIC-ONLY =====")
print("queries:", semantic["queries"])
print("Recall@1:", semantic["recall_at_1"])
print("Recall@3:", semantic["recall_at_3"])
print("MRR:", semantic["mrr"])

print("\n===== HYBRID =====")
print("queries:", hybrid["queries"])
print("Recall@1:", hybrid["recall_at_1"])
print("Recall@3:", hybrid["recall_at_3"])
print("MRR:", hybrid["mrr"])

print("\n===== DELTA =====")
for key, value in result["delta"].items():
    print(f"{key}: {value:+.4f}")

print("\n===== HYBRID QUERY RESULTS =====")
for row in hybrid["cases"]:
    label = "PASS" if row["rank"] and row["rank"] <= 3 else "FAIL"
    print(
        f"{label:4} | rank={row['rank']} | "
        f"{row['case']} | expected={row['expected']} | "
        f"top3={row['top3']}"
    )
