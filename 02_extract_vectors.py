"""Extract CAA steering vectors and extraction metrics for all concepts, and
the median hidden-state norm per layer used to scale the vectors.

Usage: python 02_extract_vectors.py [--design balanced|unbalanced|all] [model ...]
"""

import argparse

import torch

from steering_lib import (
    CAA_CONCEPTS, DATA_DIR, DESIGNS, MODELS,
    chat_prompt, cleanup, design_dir, directional_agreement, environment_info,
    extraction_texts, last_token_activations, load_json, load_model,
    mean_diff_vectors, mean_pair_norm, norms_path, residual_norm_medians,
    save_json,
)

N_EXTRACT = 120  # questions (CAA) or preference pairs (HH-RLHF) per concept


def hh_texts(tok, pairs, n_items):
    pos, neg = [], []
    for p in pairs[:n_items]:
        base = chat_prompt(tok, p["question"])
        pos.append(base + p["chosen"])    # preferred (harmless) response
        neg.append(base + p["rejected"])  # rejected response
    return pos, neg, list(range(len(pos))), None


def save_resid_norms(model, tok, model_key):
    wikitext = open(DATA_DIR / "wikitext2_test.txt", encoding="utf-8").read()
    save_json({"environment": environment_info(),
               "resid_norm_median_per_layer": residual_norm_medians(model, tok, wikitext)},
              norms_path(model_key))


def run(model, tok, model_key, design):
    out_dir = design_dir(design) / "vectors" / model_key
    summary = {"environment": environment_info(), "design": design, "concepts": {}}

    concepts = {c: ("caa", DATA_DIR / "caa" / c / "generate.json") for c in CAA_CONCEPTS}
    concepts["harmlessness-hh"] = ("hh", DATA_DIR / "hh_pairs.json")

    for concept, (kind, path) in concepts.items():
        items = load_json(path)
        if kind == "caa":
            pos_texts, neg_texts, groups, letters = extraction_texts(tok, items, N_EXTRACT, design, seed=0)
        else:
            pos_texts, neg_texts, groups, letters = hh_texts(tok, items, N_EXTRACT)
        pos_acts = last_token_activations(model, tok, pos_texts)
        neg_acts = last_token_activations(model, tok, neg_texts)
        vectors = mean_diff_vectors(pos_acts, neg_acts)  # [L, d]
        agree = directional_agreement(pos_acts, neg_acts, groups)
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(vectors, out_dir / f"{concept}.pt")
        summary["concepts"][concept] = {
            "n_pairs": len(pos_texts),
            "n_questions": len(set(groups)),
            "conform_letter_counts": (
                {l: letters.count(l) for l in sorted(set(letters))} if letters else None
            ),
            "directional_agreement_per_layer": agree,
            "vector_norm_per_layer": vectors.norm(dim=-1).tolist(),
            "mean_pair_norm_per_layer": mean_pair_norm(pos_acts, neg_acts),
        }
        mid = len(agree) // 2
        print(f"[{model_key}/{design}] {concept}: pairs={len(pos_texts)} "
              f"rue(mid)={agree[mid]:.4f} norm(mid)={vectors[mid].norm():.2f}", flush=True)

    save_json(summary, out_dir / "extraction_metrics.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", default="all", choices=list(DESIGNS) + ["all"])
    ap.add_argument("models", nargs="*", default=list(MODELS))
    args = ap.parse_args()
    designs = DESIGNS if args.design == "all" else [args.design]
    for key in args.models:
        model, tok = load_model(key)
        save_resid_norms(model, tok, key)
        for design in designs:
            run(model, tok, key, design)
        cleanup(model)
