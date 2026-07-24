"""Benchmark prompt set.

Prefers a slice of `databricks/databricks-dolly-15k` via HuggingFace
`datasets` when network access is available; otherwise falls back to the
built-in set of 40 prompts spanning four categories (factual QA, code,
summarization, long-form generation). The built-in set keeps the pipeline
fully reproducible offline.
"""

from __future__ import annotations

BUILTIN_PROMPTS = {
    "factual_qa": [
        "What causes the seasons to change on Earth?",
        "Who wrote the novel 'One Hundred Years of Solitude' and when was it published?",
        "What is the difference between speed and velocity?",
        "Explain what the Krebs cycle produces in one sentence.",
        "What are the three branches of the U.S. federal government?",
        "Which planet in our solar system has the strongest surface gravity?",
        "What does the acronym RAM stand for and what does it do?",
        "In what year did the Berlin Wall fall?",
        "What is the boiling point of water at sea level in Celsius and Fahrenheit?",
        "Name the four chambers of the human heart.",
    ],
    "code": [
        "Write a Python function that returns the n-th Fibonacci number iteratively.",
        "Write a SQL query that selects the top 5 customers by total order value.",
        "Implement binary search over a sorted list in Python and explain its complexity.",
        "Write a Python decorator that measures and prints a function's execution time.",
        "Show a minimal Flask app with one JSON endpoint that returns the current time.",
        "Write a regular expression that validates an email address, with a short explanation.",
        "Implement a thread-safe counter class in Python using a lock.",
        "Write a bash one-liner that finds the 10 largest files under the current directory.",
        "Convert this idea to code: deduplicate a list while preserving order, in Python.",
        "Write a Python generator that yields sliding windows of size k over a sequence.",
    ],
    "summarization": [
        "Summarize the plot of Romeo and Juliet in three sentences.",
        "Summarize the main arguments for and against remote work in one paragraph.",
        "Summarize how photosynthesis works for a ten-year-old.",
        "Summarize the causes of the 2008 financial crisis in under 100 words.",
        "Summarize the differences between TCP and UDP in a short paragraph.",
        "Summarize the theory of plate tectonics in two sentences.",
        "Summarize the key ideas of stoic philosophy in one paragraph.",
        "Summarize what a blockchain is without using the word 'crypto'.",
        "Summarize the water cycle in exactly four bullet points.",
        "Summarize the rules of chess for someone who has never played.",
    ],
    "long_form": [
        "Write a short story about a lighthouse keeper who discovers a message in a bottle.",
        "Write an opinion piece on whether cities should ban private cars from downtown cores.",
        "Describe a day in the life of a Mars colonist in the year 2080.",
        "Write a product announcement for a fictional translation earbud.",
        "Write a letter from a grandparent to a grandchild about life before the internet.",
        "Describe the atmosphere of a night market in vivid sensory detail.",
        "Write a motivational speech for a team that just lost a big competition.",
        "Explain, at length, why the sky is blue, building intuition step by step.",
        "Write a travel guide introduction for a fictional island nation.",
        "Write a dialogue between a philosopher and a robot about the meaning of work.",
    ],
}


def builtin_prompt_list():
    out = []
    for cat, prompts in BUILTIN_PROMPTS.items():
        for i, p in enumerate(prompts):
            out.append({"prompt_id": f"{cat}_{i:02d}", "category": cat, "text": p})
    return out


def load_prompts(source: str = "auto", n_per_category: int = 10):
    """source: 'auto' | 'builtin' | 'dolly'."""
    if source in ("auto", "dolly"):
        try:
            from datasets import load_dataset  # noqa: WPS433 (optional dep)
            ds = load_dataset("databricks/databricks-dolly-15k", split="train")
            cat_map = {
                "open_qa": "factual_qa",
                "general_qa": "factual_qa",
                "summarization": "summarization",
                "creative_writing": "long_form",
                "brainstorming": "long_form",
            }
            buckets = {v: [] for v in set(cat_map.values())}
            for row in ds:
                cat = cat_map.get(row["category"])
                if cat and len(buckets[cat]) < n_per_category:
                    text = row["instruction"]
                    if row.get("context"):
                        text += "\n\n" + row["context"][:1000]
                    buckets[cat].append(text)
                if all(len(v) >= n_per_category for v in buckets.values()):
                    break
            out = []
            for cat, prompts in buckets.items():
                for i, p in enumerate(prompts):
                    out.append({"prompt_id": f"dolly_{cat}_{i:02d}",
                                "category": cat, "text": p})
            # dolly has no code category; top up from builtin
            for i, p in enumerate(BUILTIN_PROMPTS["code"][:n_per_category]):
                out.append({"prompt_id": f"code_{i:02d}", "category": "code",
                            "text": p})
            if out:
                return out
        except Exception:
            if source == "dolly":
                raise
    return builtin_prompt_list()
