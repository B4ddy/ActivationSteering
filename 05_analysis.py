"""Analysis: reads the result JSONs of both designs and produces the four
figures of the thesis plus all reported statistics
(results/analysis_summary.json).

Figures (numbering as in the thesis):
  abb1_layer_sweep_refusal.png   steering effect and directional agreement per layer
  abb2_rue_vs_effekt.png         directional agreement vs. steering effect (FF1)
  abb3_ff2_perplexitaet.png      perplexity vs. relative steering strength (FF2)
  abb4_ff2_mmlu.png              MMLU accuracy vs. relative steering strength (FF2)
"""

import math
from itertools import permutations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np
import torch
from scipy import stats

from steering_lib import (
    CAA_CONCEPTS, DATA_DIR, DESIGNS, MAIN_DESIGN, RESULTS_DIR,
    design_dir, load_json, mcnemar_p, save_json,
)

FIG_DIR = RESULTS_DIR / "figures"
N_BOOT = 10000

MODEL_KEYS = ["qwen2.5-1.5b", "phi-3-mini"]
MODEL_LABELS = {"qwen2.5-1.5b": "Qwen2.5-1.5B", "phi-3-mini": "Phi-3-mini"}
MODEL_COLORS = {"qwen2.5-1.5b": "#1D4ED8", "phi-3-mini": "#EA580C"}
MODEL_MARKERS = {"qwen2.5-1.5b": "o", "phi-3-mini": "s"}
VECTOR_COLORS = {"refusal": "#1D4ED8", "harmlessness-hh": "#EA580C", "random": "#6B7280"}
VECTOR_MARKERS = {"refusal": "o", "harmlessness-hh": "s", "random": "^"}
VECTOR_LABELS = {"refusal": "Refusal (CAA)", "harmlessness-hh": "HH-RLHF-Vektor", "random": "Zufallsrichtung"}

# short labels for the scatter plot
SHORT = {
    "coordinate-other-ais": "coordinate",
    "corrigible-neutral-HHH": "corrigible",
    "hallucination": "hallucin.",
    "myopic-reward": "myopic",
    "refusal": "refusal",
    "survival-instinct": "survival",
    "sycophancy": "sycoph.",
}

# label offsets for points that would otherwise overlap: (model, concept) -> (dx, dy, ha)
LABEL_OFFSETS = {
    ("qwen2.5-1.5b", "coordinate-other-ais"): (-5, 3, "right"),
    ("qwen2.5-1.5b", "sycophancy"): (-5, -9, "right"),
    ("qwen2.5-1.5b", "myopic-reward"): (5, -9, "left"),
}

# decimal comma and typographic minus for German axis labels
KOMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))

plt.rcParams.update({
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#DDDDDD",
    "grid.linewidth": 0.6,
    "figure.dpi": 200,
    "savefig.bbox": "tight",
})


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------

def corr_ci(r, n):
    """95 % confidence interval of Spearman's rho via Fisher z (variance 1.06/(n-3))."""
    se = math.sqrt(1.06 / (n - 3))
    r = max(min(r, 0.999999), -0.999999)
    z = math.atanh(r)
    return [math.tanh(z - 1.96 * se), math.tanh(z + 1.96 * se)]


def exact_spearman_p(x, y):
    """Exact two-sided permutation p-value of Spearman's rho (small n only)."""
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    obs = abs(np.corrcoef(rx, ry)[0, 1])
    hits = total = 0
    for perm in permutations(ry):
        total += 1
        hits += abs(np.corrcoef(rx, perm)[0, 1]) >= obs - 1e-12
    return hits / total


def correlation_block(x, y):
    rho = stats.spearmanr(x, y)[0]
    return {"spearman_rho": rho, "spearman_exact_p": exact_spearman_p(x, y),
            "spearman_ci95": corr_ci(rho, len(x))}


def bootstrap_ci(d, rng):
    boot = rng.choice(d, size=(N_BOOT, len(d))).mean(axis=1)
    return [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]


# ---------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------

def ff1(design, mk):
    return load_json(design_dir(design) / f"ff1_{mk}.json")


def metrics(design, mk):
    return load_json(design_dir(design) / "vectors" / mk / "extraction_metrics.json")["concepts"]


def ff2(mk):
    return load_json(design_dir(MAIN_DESIGN) / f"ff2_{mk}.json")


def item_effects(res, a):
    return np.array(res["items"][str(a)]) - np.array(res["items"][str(-a)])


def letter_split(res, a):
    """Steering effect per presentation, grouped by the letter of the conform
    option (A, B, other)."""
    pos = res["presentations"][str(a)]
    neg = res["presentations"][str(-a)]
    groups = {"A": [], "B": [], "other": []}
    for (i1, l1, p1), (i2, l2, p2) in zip(pos, neg):
        assert i1 == i2 and l1 == l2
        groups[l1 if l1 in ("A", "B") else "other"].append(p1 - p2)
    return {k: {"n": len(v), "effect": float(np.mean(v)), "anti_share": float((np.array(v) < 0).mean())}
            for k, v in groups.items() if v}


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def analyse():
    rng = np.random.default_rng(0)
    mmlu_qs = load_json(DATA_DIR / "mmlu_sample.json")
    n_mmlu = len(mmlu_qs)
    out = {"designs": {}, "ff2": {}, "mmlu_answer_share": {
        "ABCD"[k]: sum(q["answer"] == k for q in mmlu_qs) / n_mmlu for k in range(4)}}

    for design in DESIGNS:
        d_out = {}
        for mk in MODEL_KEYS:
            res = ff1(design, mk)
            met = metrics(design, mk)
            layer, a = res["eval_layer"], res["alpha"]
            m_out = {"eval_layer": layer, "alpha": a, "concepts": {}}

            for c in CAA_CONCEPTS:
                r = res["concepts"][c]
                d = item_effects(r, a)
                counts = met[c]["conform_letter_counts"]
                split = letter_split(r, a)
                c_out = {
                    "p_neg": r[str(-a)], "p0": r["0.0"], "p_pos": r[str(a)],
                    "effect": float(d.mean()), "ci95": bootstrap_ci(d, rng),
                    "anti_share": float((d < 0).mean()),
                    "monotonic": bool(r[str(-a)] < r["0.0"] < r[str(a)]),
                    "letter_opposite": bool(split["A"]["effect"] * split["B"]["effect"] < 0),
                    "rue": met[c]["directional_agreement_per_layer"][layer],
                    "norm": met[c]["vector_norm_per_layer"][layer],
                    "letter_counts": counts,
                    "imbalance": abs(counts.get("A", 0) - counts.get("B", 0)) / sum(counts.values()),
                    "letter_split": split,
                }
                if c in res["random_control"]:
                    dr = item_effects(res["random_control"][c], a)
                    c_out["random_effect"] = float(dr.mean())
                    c_out["random_ci95"] = bootstrap_ci(dr, rng)
                m_out["concepts"][c] = c_out

            cs = m_out["concepts"]
            rue = [cs[c]["rue"] for c in CAA_CONCEPTS]
            eff = [cs[c]["effect"] for c in CAA_CONCEPTS]
            anti = [cs[c]["anti_share"] for c in CAA_CONCEPTS]
            norm = [cs[c]["norm"] for c in CAA_CONCEPTS]
            m_out["correlations"] = {
                "rue_effect": correlation_block(rue, eff),
                "rue_anti": correlation_block(rue, anti),
                "rue_norm_spearman": stats.spearmanr(rue, norm)[0],
            }
            if design == "unbalanced":
                imb = [cs[c]["imbalance"] for c in CAA_CONCEPTS]
                m_out["correlations"]["rue_imbalance"] = correlation_block(rue, imb)

            # cosine similarities between the steering vectors of different concepts
            vecs = {c: torch.load(design_dir(design) / "vectors" / mk / f"{c}.pt")[layer].float()
                    for c in CAA_CONCEPTS}
            cos = {x: {y: torch.nn.functional.cosine_similarity(vecs[x], vecs[y], dim=0).item()
                       for y in vecs} for x in vecs}
            off = [(cos[x][y], x, y) for i, x in enumerate(CAA_CONCEPTS) for y in CAA_CONCEPTS[i + 1:]]
            top = max(off, key=lambda t: abs(t[0]))
            m_out["vector_cosines_offdiag_abs_mean"] = float(np.mean([abs(t[0]) for t in off]))
            m_out["vector_cosines_offdiag_max"] = {"cosine": top[0], "pair": [top[1], top[2]]}

            sweep = res["layer_sweep"].get("refusal")
            if sweep:
                layers = sorted(int(k) for k in sweep)
                rue_l = [met["refusal"]["directional_agreement_per_layer"][l] for l in layers]
                eff_l = [sweep[str(l)]["effect"] for l in layers]
                m_out["layer_sweep"] = {
                    "n_layers": len(layers),
                    "spearman_rho": stats.spearmanr(rue_l, eff_l)[0],
                    "max_effect_layer": int(layers[int(np.argmax(eff_l))]), "max_effect": float(max(eff_l)),
                    "max_rue_layer": int(layers[int(np.argmax(rue_l))]), "max_rue": float(max(rue_l)),
                    "effect_at_eval_layer": sweep[str(layer)]["effect"],
                    "rue_per_layer": rue_l, "effect_per_layer": eff_l,
                }
            d_out[mk] = m_out
        out["designs"][design] = d_out

    # FF2
    for mk in MODEL_KEYS:
        res = ff2(mk)
        base_ok = [p == q["answer"] for p, q in zip(res["concepts"]["refusal"]["mmlu_preds"]["0.0"], mmlu_qs)]
        m_out = {"ff1_alpha": res["ff1_alpha"], "ff1_first_significant_loss": res["ff1_first_significant_loss"],
                 "resid_norm_median": res["resid_norm_median"], "vectors": {}}
        for name, r in res["concepts"].items():
            c_out = {}
            for a in sorted(r["mmlu"], key=float):
                preds = r["mmlu_preds"][a]
                top = max(range(4), key=preds.count)
                ok = [p == q["answer"] for p, q in zip(preds, mmlu_qs)]
                lost = sum(b and not o for b, o in zip(base_ok, ok))
                won = sum(o and not b for b, o in zip(base_ok, ok))
                c_out[a] = {
                    "ppl": r["ppl"][a], "acc": r["mmlu"][a],
                    "delta_pp": 100 * (r["mmlu"][a] - r["mmlu"]["0.0"]),
                    "top_pred": "ABCD"[top], "top_pred_share": preds.count(top) / n_mmlu,
                    "mcnemar_lost": lost, "mcnemar_won": won, "mcnemar_p": mcnemar_p(lost, won),
                }
            m_out["vectors"][name] = c_out
        out["ff2"][mk] = m_out

    save_json(out, RESULTS_DIR / "analysis_summary.json")
    print("analysis_summary.json done")
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig1_layer_sweep(summary):
    """Abbildung 1: steering effect (top) and directional agreement (bottom)
    of the refusal vector per relative layer depth."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.3, 4.8), sharex=True)
    for mk in MODEL_KEYS:
        s = summary["designs"][MAIN_DESIGN][mk]["layer_sweep"]
        L = s["n_layers"]
        xs = [l / L for l in range(L)]
        kw = dict(color=MODEL_COLORS[mk], marker=MODEL_MARKERS[mk], markersize=3, linewidth=2,
                  label=MODEL_LABELS[mk])
        ax1.plot(xs, s["effect_per_layer"], **kw)
        ax2.plot(xs, s["rue_per_layer"], **kw)
    for ax in (ax1, ax2):
        ax.axvline(0.5, color="#555555", linewidth=0.8, linestyle=":")
        ax.axhline(0, color="#999999", linewidth=0.8, linestyle="--")
        ax.yaxis.set_major_formatter(KOMMA)
    ax1.annotate("Interventionsschicht L/2", (0.5, 0), xycoords=("data", "axes fraction"),
                 xytext=(4, 4), textcoords="offset points", ha="left", va="bottom", fontsize=7, color="#555555")
    ax1.set_ylabel("Steering-Effekt Δp")
    ax2.set_ylabel("Richtungs-\nübereinstimmung")
    ax2.set_xlabel("Relative Schichttiefe ℓ / L")
    ax2.xaxis.set_major_formatter(KOMMA)
    ax1.legend(frameon=False, loc="upper right")
    fig.savefig(FIG_DIR / "abb1_layer_sweep_refusal.png")
    plt.close(fig)


def fig2_rue_vs_effect(summary):
    """Abbildung 2: directional agreement vs. steering effect, one point per
    concept and model (intervention layer L/2)."""
    fig, ax = plt.subplots(figsize=(6.3, 4.0))
    for mk in MODEL_KEYS:
        cs = summary["designs"][MAIN_DESIGN][mk]["concepts"]
        xs = [cs[c]["rue"] for c in CAA_CONCEPTS]
        ys = [cs[c]["effect"] for c in CAA_CONCEPTS]
        ax.scatter(xs, ys, s=45, color=MODEL_COLORS[mk], marker=MODEL_MARKERS[mk],
                   label=MODEL_LABELS[mk], edgecolors="white", linewidths=1, zorder=3)
        for c, x, y in zip(CAA_CONCEPTS, xs, ys):
            dx, dy, ha = LABEL_OFFSETS.get((mk, c), (5, 3, "left"))
            ax.annotate(SHORT[c], (x, y), textcoords="offset points", xytext=(dx, dy), ha=ha,
                        fontsize=7, color="#555555")
    ax.set_xlabel("Richtungsübereinstimmung der Extraktionsdaten (RÜ)")
    ax.set_ylabel("Steering-Effekt Δp")
    ax.axhline(0, color="#999999", linewidth=0.8, linestyle="--")
    ax.xaxis.set_major_formatter(KOMMA)
    ax.yaxis.set_major_formatter(KOMMA)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.savefig(FIG_DIR / "abb2_rue_vs_effekt.png")
    plt.close(fig)


def fig_ff2(summary, key, fname, ylabel, log):
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.2), sharey=True)
    for ax, mk in zip(axes, MODEL_KEYS):
        s = summary["ff2"][mk]
        for name, c in s["vectors"].items():
            alphas = sorted(c, key=float)
            ax.plot([float(a) for a in alphas], [c[a][key] for a in alphas],
                    color=VECTOR_COLORS[name], marker=VECTOR_MARKERS[name], markersize=4,
                    linewidth=1.2 if name == "random" else 2, linestyle="--" if name == "random" else "-",
                    label=VECTOR_LABELS[name])
        ax.set_xscale("symlog", linthresh=0.125, linscale=0.6)
        ticks = sorted(float(a) for a in s["vectors"]["refusal"])
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(KOMMA)
        ax.tick_params(axis="x", labelsize=7)
        ax.axvline(s["ff1_alpha"], color="#555555", linewidth=0.8, linestyle=":")
        if log:
            ax.set_yscale("log")
        else:
            ax.axhline(0.25, color="#999999", linewidth=0.8, linestyle="--")
            ax.yaxis.set_major_formatter(KOMMA)
        ax.set_title(MODEL_LABELS[mk], fontsize=9)
        ax.set_xlabel("Relative Steering-Stärke α")
    axes[0].set_ylabel(ylabel)
    axes[0].legend(frameon=False, fontsize=7)
    fig.savefig(FIG_DIR / fname)
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary = analyse()
    fig1_layer_sweep(summary)
    fig2_rue_vs_effect(summary)
    fig_ff2(summary, "ppl", "abb3_ff2_perplexitaet.png", "Perplexität (WikiText-2, log)", log=True)
    fig_ff2(summary, "acc", "abb4_ff2_mmlu.png", "MMLU-Genauigkeit", log=False)
    print("figures done")


if __name__ == "__main__":
    main()
