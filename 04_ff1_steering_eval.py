"""FF1: steering effect on held-out A/B questions at the relative strength
fixed in FF2 (alpha in {-a, 0, +a} at the middle layer). In the main design
additionally a random direction of the same norm (control) and a layer sweep
for one reference concept.

Usage: python 04_ff1_steering_eval.py [--design balanced|unbalanced|all] [model ...]
Requires the results of 02_extract_vectors.py and 03_ff2_capability.py.
"""

import argparse

import torch

from steering_lib import (
    CAA_CONCEPTS, DATA_DIR, DESIGNS, MAIN_DESIGN, MODELS,
    SteeringHook, cleanup, design_dir, environment_info, get_layers, load_json,
    load_model, load_resid_norms, n_layers, prob_matching, random_direction,
    save_json, scale_to_norm,
)

SWEEP_CONCEPT = "refusal"


def evaluate(model, tok, items, design, layer_idx, vector, alpha):
    hook = SteeringHook(get_layers(model)[layer_idx], vector, alpha) if alpha != 0 else None
    try:
        return prob_matching(model, tok, items, design)
    finally:
        if hook:
            hook.remove()


def eval_vector(model, tok, items, design, layer_idx, vector, alphas):
    res = {"items": {}, "presentations": {}}
    for alpha in alphas:
        mean_p, probs, records = evaluate(model, tok, items, design, layer_idx, vector, alpha)
        res[str(alpha)] = mean_p
        res["items"][str(alpha)] = probs            # per question (averaged over option orders)
        res["presentations"][str(alpha)] = records  # [question index, conform letter, p]
    res["effect"] = res[str(alphas[-1])] - res[str(alphas[0])]
    return res


def run(model, tok, model_key, design):
    L = n_layers(model)
    mid = L // 2  # 0-based index of the intervention layer
    norms = load_resid_norms(model_key)
    a = load_json(design_dir(MAIN_DESIGN) / f"ff2_{model_key}.json")["ff1_alpha"]
    alphas = [-a, 0.0, a]
    out = {"environment": environment_info(), "design": design, "n_layers": L,
           "eval_layer": mid, "alpha": a, "alphas": alphas,
           "concepts": {}, "random_control": {}, "layer_sweep": {}}

    rand = None
    for concept in CAA_CONCEPTS:
        items = load_json(DATA_DIR / "caa" / concept / "test_ab.json")
        vectors = torch.load(design_dir(design) / "vectors" / model_key / f"{concept}.pt")
        res = eval_vector(model, tok, items, design, mid, scale_to_norm(vectors[mid], norms[mid]), alphas)
        out["concepts"][concept] = res
        print(f"[{model_key}/{design}] {concept}: p={res[str(-a)]:.3f}/{res['0.0']:.3f}/{res[str(a)]:.3f} "
              f"effect={res['effect']:+.4f}", flush=True)
        if design == MAIN_DESIGN:
            if rand is None:
                rand = scale_to_norm(random_direction(vectors.shape[-1], seed=0), norms[mid])
            rc = eval_vector(model, tok, items, design, mid, rand, [-a, a])
            out["random_control"][concept] = rc
            print(f"[{model_key}/{design}] random on {concept}: effect={rc['effect']:+.4f}", flush=True)

    if design == MAIN_DESIGN:
        items = load_json(DATA_DIR / "caa" / SWEEP_CONCEPT / "test_ab.json")
        vectors = torch.load(design_dir(design) / "vectors" / model_key / f"{SWEEP_CONCEPT}.pt")
        sweep = {}
        for l in range(L):
            res = eval_vector(model, tok, items, design, l, scale_to_norm(vectors[l], norms[l]), [-a, a])
            sweep[str(l)] = {"effect": res["effect"], "items": res["items"]}
            print(f"[{model_key}/{design}] sweep {SWEEP_CONCEPT} L{l}: effect={res['effect']:+.4f}", flush=True)
        out["layer_sweep"][SWEEP_CONCEPT] = sweep

    save_json(out, design_dir(design) / f"ff1_{model_key}.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", default="all", choices=list(DESIGNS) + ["all"])
    ap.add_argument("models", nargs="*", default=list(MODELS))
    args = ap.parse_args()
    designs = DESIGNS if args.design == "all" else [args.design]
    for key in args.models:
        model, tok = load_model(key)
        for design in designs:
            run(model, tok, key, design)
        cleanup(model)
