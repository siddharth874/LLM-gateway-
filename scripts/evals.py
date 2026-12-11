"""Offline evals: no API keys, no network after the embedding model is cached.

Run:  python -m scripts.evals
"""

from collections.abc import Callable

import numpy as np

from app.cache.embedder import load_embedder
from app.config import Settings
from app.router.classifier import ComplexityRouter

# Pairs that mean the same thing: a cache SHOULD answer the second from the first.
SAME = [
    ("What is the capital of France?", "Tell me the capital city of France"),
    ("How do I reverse a string in Python?", "What's the way to reverse a string in Python?"),
    ("Who wrote Romeo and Juliet?", "Which author wrote Romeo and Juliet?"),
    ("How many days are in a leap year?", "How many days does a leap year have?"),
    ("What is the boiling point of water?", "At what temperature does water boil?"),
    ("Explain what an API is.", "Can you explain what an API is?"),
    ("How do I center a div in CSS?", "What is the way to center a div using CSS?"),
    ("Translate good morning to Spanish.", "How do you say good morning in Spanish?"),
    ("What does HTTP stand for?", "What is HTTP an abbreviation of?"),
    ("How do I install numpy with pip?", "What command installs numpy using pip?"),
    ("What is the largest planet?", "Which planet is the biggest?"),
    ("Give me a synonym for happy.", "What is another word for happy?"),
]
# Look-alikes that need a DIFFERENT answer: a cache must NOT answer these from each other.
DIFFERENT = [
    ("What is the capital of France?", "What is the capital of Spain?"),
    ("How do I reverse a string in Python?", "How do I reverse a list in Python?"),
    ("Who wrote Romeo and Juliet?", "Who wrote Hamlet?"),
    ("How many days are in a leap year?", "How many days are in February?"),
    ("What is the boiling point of water?", "What is the freezing point of water?"),
    ("Explain what an API is.", "Explain what a database is."),
    ("How do I center a div in CSS?", "How do I center text in CSS?"),
    ("Translate good morning to Spanish.", "Translate good morning to French."),
    ("What does HTTP stand for?", "What does HTTPS stand for?"),
    ("How do I install numpy with pip?", "How do I uninstall numpy with pip?"),
    ("What is the largest planet?", "What is the smallest planet?"),
    ("Give me a synonym for happy.", "Give me an antonym for happy."),
]
# Held out: none of these appear in app/router/training_data.jsonl.
HELD_OUT_SIMPLE = [
    "What is the tallest mountain on Earth?", "Say good night in German.", "What is 9 times 8?",
    "Who discovered penicillin?", "What is the plural of child?", "Is a whale a mammal?",
    "What does RAM stand for?", "Name the seven days of the week.",
    "What is the freezing point of water in Celsius?", "Give me an antonym for brave.",
]
HELD_OUT_COMPLEX = [
    "Design a job queue with retries and exactly-once semantics, and explain duplicate deliveries.",
    "Compare B-trees and LSM-trees for a write-heavy workload and recommend one with reasons.",
    "Write a Python script that watches a folder and deduplicates files by hash, then explain the memory trade-offs.",
    "Explain how OAuth 2.0 PKCE prevents authorization code interception, step by step.",
    "Analyze the failure modes of leader-follower database replication and propose mitigations.",
    "Plan a zero-downtime migration of a payments database from MySQL to Postgres, including rollback.",
    "Debug why a React component re-renders endlessly when a prop is an inline object, and fix it.",
    "Derive the time complexity of quicksort in the average and worst case and prove each bound.",
    "Create a rate-limiting strategy for a public API with burst traffic and compare the algorithms.",
    "Evaluate microservices versus a modular monolith for a five-person startup and justify your answer.",
]
BARS = (0.88, 0.90, 0.92, 0.95)


def similarity(embed: Callable[[str], np.ndarray], a: str, b: str) -> float:
    first, second = np.asarray(embed(a)), np.asarray(embed(b))
    return float(first @ second / (np.linalg.norm(first) * np.linalg.norm(second)))


def cache_report(
    embed: Callable[[str], np.ndarray], bars: tuple[float, ...] = BARS
) -> dict[float, tuple[int, int]]:
    """For each bar: (paraphrases found, wrong hits)."""
    same = [similarity(embed, a, b) for a, b in SAME]
    different = [similarity(embed, a, b) for a, b in DIFFERENT]
    return {bar: (sum(s >= bar for s in same), sum(s >= bar for s in different)) for bar in bars}


def router_report(router: ComplexityRouter) -> dict[str, int]:
    simple_ok = sum(router.classify(p) == "simple" for p in HELD_OUT_SIMPLE)
    cheap_for_hard = sum(router.classify(p) == "simple" for p in HELD_OUT_COMPLEX)
    return {
        "simple_to_cheap": simple_ok,  # right: saves money
        "complex_to_strong": len(HELD_OUT_COMPLEX) - cheap_for_hard,  # right: keeps quality
        "complex_to_cheap": cheap_for_hard,  # the costly mistake: a hard prompt gets a weak model
    }


def main() -> None:
    chosen = Settings.model_fields["cache_threshold"].default
    embed = load_embedder()
    if embed is None:
        print("Embedding model unavailable: cache eval skipped.")
    else:
        print(f"Semantic cache: {len(SAME)} paraphrase pairs, {len(DIFFERENT)} look-alike pairs")
        print("  bar    paraphrases found   wrong hits")
        for bar, (found, wrong) in cache_report(embed).items():
            note = "  <- chosen" if bar == chosen else ""
            print(f"  {bar:.2f}   {found:2d} / {len(SAME)}             {wrong:2d} / {len(DIFFERENT)}{note}")
    report = router_report(ComplexityRouter())
    print(f"\nRouter on {len(HELD_OUT_SIMPLE) + len(HELD_OUT_COMPLEX)} held-out prompts")
    print(f"  simple sent to the cheap model:   {report['simple_to_cheap']} / {len(HELD_OUT_SIMPLE)}")
    print(f"  complex sent to the strong model: {report['complex_to_strong']} / {len(HELD_OUT_COMPLEX)}")
    print(f"  complex wrongly sent to cheap:    {report['complex_to_cheap']}  (the costly mistake)")


if __name__ == "__main__":
    main()
