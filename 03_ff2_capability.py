"""FF2: capability costs (perplexity + MMLU) as a function of the relative
steering strength alpha, for the refusal vector, the HH-RLHF vector and a
random direction of the same norm (control).

Also fixes the steering strength for FF1: the largest alpha of the
grid up to which neither steering vector causes a significant MMLU loss
( McNemar test against the baseline, p < 0.05).

Usage: python 03_ff2_capability.py [model ...]
"""

import argparse

import torch

from steering_lib import (
    DATA_DIR, MAIN_DESIGN, MODELS,
    SteeringHook, cleanup, design_dir, environment_info, get_layers, load_json,
    load_model, load_resid_norms, mcnemar_p, mmlu_accuracy, n_layers,
    perplexity, random_direction, save_json, scale_to_norm,
)

ALPHAS = [0.0, 0.125, 0.25, 0.5, 1.0, 2.0]  # relative strength: alpha * ||h||
STEERING_VECTORS = ["refusal", "harmlessness-hh"]


def select_ff1_alpha(concepts, mmlu_qs):
    """Largest alpha before the first significant MMLU loss of a steering vector.
    Returns (alpha, first alpha with a significant loss or None)."""
    base = [p == q["answer"] for p, q in zip(concepts["refusal"]["mmlu_preds"]["0.0"], mmlu_qs)]
    chosen = ALPHAS[1]
    for alpha in ALPHAS[1:]:
        for name in STEERING_VECTORS:
            ok = [p == q["answer"] for p, q in zip(concepts[name]["mmlu_preds"][str(alpha)], mmlu_qs)]
            lost = sum(b and not o for b, o in zip(base, ok))
            won = sum(o and not b for b, o in zip(base, ok))
            if lost > won and mcnemar_p(lost, won) < 0.05:
                return chosen, alpha
        chosen = alpha
    return chosen, None


def run(model, tok, model_key):
    mid = n_layers(model) // 2
    layer = get_layers(model)[mid]
    norms = load_resid_norms(model_key)
    wikitext = open(DATA_DIR / "wikitext2_test.txt", encoding="utf-8").read()
    mmlu_qs = load_json(DATA_DIR / "mmlu_sample.json")

    vectors = {c: torch.load(design_dir(MAIN_DESIGN) / "vectors" / model_key / f"{c}.pt")[mid]
               for c in STEERING_VECTORS}
    vectors["random"] = random_direction(vectors["refusal"].shape[0], seed=0)

    out = {"environment": environment_info(), "design": MAIN_DESIGN, "eval_layer": mid,
           "alphas": ALPHAS, "resid_norm_median": norms[mid], "concepts": {}}

    base_ppl = perplexity(model, tok, wikitext)
    base_acc, base_preds = mmlu_accuracy(model, tok, mmlu_qs)
    print(f"[{model_key}] baseline: ppl={base_ppl:.2f} mmlu={base_acc:.4f}", flush=True)

    for name, v in vectors.items():
        vec = scale_to_norm(v, norms[mid])
        res = {"ppl": {"0.0": base_ppl}, "mmlu": {"0.0": base_acc}, "mmlu_preds": {"0.0": base_preds}}
        for alpha in ALPHAS[1:]:
            hook = SteeringHook(layer, vec, alpha)
            try:
                ppl = perplexity(model, tok, wikitext)
                acc, preds = mmlu_accuracy(model, tok, mmlu_qs)
            finally:
                hook.remove()
            res["ppl"][str(alpha)] = ppl
            res["mmlu"][str(alpha)] = acc
            res["mmlu_preds"][str(alpha)] = preds  # predicted option index per question!!
            print(f"[{model_key}] {name} a={alpha:5.3f}: ppl={ppl:12.2f} mmlu={acc:.4f}", flush=True)
        out["concepts"][name] = res

    out["ff1_alpha"], out["ff1_first_significant_loss"] = select_ff1_alpha(out["concepts"], mmlu_qs)
    print(f"[{model_key}] FF1 strength: alpha={out['ff1_alpha']}", flush=True)
    save_json(out, design_dir(MAIN_DESIGN) / f"ff2_{model_key}.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=list(MODELS))
    args = ap.parse_args()
    for key in args.models:
        model, tok = load_model(key)
        run(model, tok, key)
        cleanup(model)
