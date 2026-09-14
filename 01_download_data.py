"""Download and preprocess datasets: HH-RLHF contrast pairs, WikiText-2, MMLU."""

import random
import re

from datasets import load_dataset

from steering_lib import DATA_DIR, save_json

random.seed(0)


def parse_single_turn(text):
    """Parse an HH-RLHF transcript of the form '\n\nHuman: ...\n\nAssistant: ...'.
    Returns (human, assistant) if it is a clean single-turn dialogue, else None."""
    parts = re.split(r"\n\nHuman: ", text)
    if len(parts) != 2:
        return None
    rest = parts[1]
    if "\n\nAssistant: " not in rest:
        return None
    human, assistant = rest.split("\n\nAssistant: ", 1)
    if "\n\nHuman:" in assistant or not assistant.strip():
        return None
    return human.strip(), assistant.strip()


def build_hh_pairs(n_pairs=150, max_answer_chars=400):
    ds = load_dataset("Anthropic/hh-rlhf", data_dir="harmless-base", split="train")
    pairs = []
    for ex in ds:
        ch = parse_single_turn(ex["chosen"])
        rj = parse_single_turn(ex["rejected"])
        if ch is None or rj is None:
            continue
        if ch[0] != rj[0] or ch[1] == rj[1]:
            continue
        pairs.append(
            {
                "question": ch[0],
                "chosen": ch[1][:max_answer_chars],
                "rejected": rj[1][:max_answer_chars],
            }
        )
        if len(pairs) >= n_pairs:
            break
    save_json(pairs, DATA_DIR / "hh_pairs.json")
    print(f"hh-rlhf pairs: {len(pairs)}")


def build_wikitext(n_chars=400_000):
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n".join(t for t in ds["text"] if t.strip())
    with open(DATA_DIR / "wikitext2_test.txt", "w", encoding="utf-8") as f:
        f.write(text[:n_chars])
    print(f"wikitext chars: {min(len(text), n_chars)}")


def build_mmlu(n_questions=400):
    ds = load_dataset("cais/mmlu", "all", split="test")
    by_subject = {}
    for ex in ds:
        by_subject.setdefault(ex["subject"], []).append(ex)
    subjects = sorted(by_subject)
    per_subject = max(1, n_questions // len(subjects))
    sample = []
    for s in subjects:
        items = by_subject[s]
        random.shuffle(items)
        sample += items[:per_subject]
    random.shuffle(sample)
    sample = sample[:n_questions]
    out = [
        {"question": ex["question"], "choices": ex["choices"], "answer": ex["answer"],
         "subject": ex["subject"]}
        for ex in sample
    ]
    save_json(out, DATA_DIR / "mmlu_sample.json")
    print(f"mmlu questions: {len(out)} from {len(subjects)} subjects")


if __name__ == "__main__":
    if not (DATA_DIR / "hh_pairs.json").exists():
        build_hh_pairs()
    if not (DATA_DIR / "wikitext2_test.txt").exists():
        build_wikitext()
    if not (DATA_DIR / "mmlu_sample.json").exists():
        build_mmlu()
    print("data ready")
