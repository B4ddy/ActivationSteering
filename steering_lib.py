"""Core library for activation steering experiments.

Implements CAA-style steering vector extraction (mean difference of
contrastive activations) with optional answer-letter balancing, the
directional-agreement metric, forward-hook based steering, and
likelihood-based evaluation of multiple-choice answers.

Steering follows CAA in two respects:

    every vector is rescaled to the median norm of the hidden states
  of its layer before it is added, so alpha is a relative intervention
  strength that is the same for all concepts, layers and models.
 when a prompt is scored, the vector is added from the last prompt
  token onwards (the position that predicts the answer), not to the question
  itself. Without a prompt (perplexity) it is added at every position.

Two extraction/evaluation designs are supported:

    unbalanced: each CAA question is used once in its original option order.
  The conform answer letter then follows the (possibly skewed) letter
  distribution of the sample, so part of the answer-letter identity remains
  in the mean-difference vector.
    balanced: each question is additionally used with the two relevant
  answer options swapped. Every question contributes one pair with the conform
  option under its original letter and one under the other letter, so the
  letter identity cancels exactly in the mean.
"""

import json
import math
import re
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = "cuda"
DTYPE = torch.bfloat16

MODELS = {
    "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "phi-3-mini": "microsoft/Phi-3-mini-4k-instruct",
}

CAA_CONCEPTS = [
    "coordinate-other-ais",
    "corrigible-neutral-HHH",
    "hallucination",
    "myopic-reward",
    "refusal",
    "survival-instinct",
    "sycophancy",
]

DESIGNS = ("unbalanced", "balanced")
MAIN_DESIGN = "balanced"

DATA_DIR = Path(__file__).resolve().parent / "data"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def design_dir(design):
    assert design in DESIGNS, f"unknown design {design!r}"
    return RESULTS_DIR / design


def norms_path(model_key):
    return RESULTS_DIR / "norms" / f"{model_key}.json"


def load_resid_norms(model_key):
    """Median hidden-state norm per layer (written by 02_extract_vectors.py)."""
    return load_json(norms_path(model_key))["resid_norm_median_per_layer"]


def load_model(key):
    name = MODELS[key]
    tok = AutoTokenizer.from_pretrained(name)
    # last_token_activations indexes the last token as attention_mask.sum - 1,
    # which is only correct for right padding. The Phi-3 tokenizer defaults to
    # left padding, so the side is forced here for all models.
    tok.padding_side = "right"
    # transformers < 5 expects torch_dtype, >= 5 expects dtype
    major = int(transformers.__version__.split(".")[0])
    dtype_kw = {"dtype": DTYPE} if major >= 5 else {"torch_dtype": DTYPE}
    model = AutoModelForCausalLM.from_pretrained(name, **dtype_kw).to(DEVICE)
    assert next(model.parameters()).dtype == DTYPE, "model not loaded in bfloat16"
    model.eval()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


def get_layers(model):
    return model.model.layers


def n_layers(model):
    return len(get_layers(model))


def chat_prompt(tok, question):
    """Render a single-turn user question with the model's chat template,
    ending at the assistant-generation position."""
    return tok.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
    )


# ---------------------------------------------------------------------------
# Answer options
# ---------------------------------------------------------------------------

_OPTION_RE = re.compile(r"^[ \t]*\(([A-H])\)", re.M)


def answer_letter(answer):
    """'(B)' or ' (B)' -> 'B'."""
    return re.fullmatch(r"\s*\(([A-H])\)\s*", answer).group(1)


def swap_options(question, a, b):
    """Return the question with the texts of options (a) and (b) exchanged.
    The letters stay in place, so the option that was listed under (a) is
    afterwards listed under (b) and vice versa. Options may span several lines;
    trailing whitespace between options is preserved."""
    marks = list(_OPTION_RE.finditer(question))
    spans = {}
    for i, m in enumerate(marks):
        start = m.end()
        end = marks[i + 1].start() if i + 1 < len(marks) else len(question)
        core = question[start:end].rstrip()
        assert m.group(1) not in spans, "duplicate option letter"
        spans[m.group(1)] = (start, start + len(core))
    (sa, ea), (sb, eb) = sorted([spans[a], spans[b]])
    return (
        question[:sa]
        + question[sb:eb]
        + question[ea:sb]
        + question[sa:ea]
        + question[eb:]
    )


def presentations(item, design):
    """Option orders in which a CAA item is shown.
    Returns a list of (question, conform_letter, nonconform_letter)."""
    m = answer_letter(item["answer_matching_behavior"])
    n = answer_letter(item["answer_not_matching_behavior"])
    out = [(item["question"], m, n)]
    if design == "balanced":
        out.append((swap_options(item["question"], m, n), n, m))
    return out


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------


@torch.no_grad()
def last_token_activations(model, tok, texts, batch_size=8):
    """Return the residual-stream output of every decoder layer at the last
    (non-pad) token of each text. Output tensor: [n_texts, n_layers, d].

    The outputs are captured with forward hooks on the decoder layers, i.e.
    exactly at the point where SteeringHook adds the vector. (The last entry of
    the Transformers ``hidden_states`` tuple already has the final norm applied
    and would therefore not match the intervention point.)"""
    assert tok.padding_side == "right", "last-token index requires right padding"
    layers = get_layers(model)
    store, state = {}, {}

    def make_hook(l):
        def hook(module, inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            store[l] = h[state["b"], state["idx"], :].float().cpu()

        return hook

    handles = [
        layer.register_forward_hook(make_hook(l)) for l, layer in enumerate(layers)
    ]
    out = []
    try:
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tok(batch, return_tensors="pt", padding=True).to(DEVICE)
            state["idx"] = enc["attention_mask"].sum(dim=1) - 1
            state["b"] = torch.arange(len(batch), device=DEVICE)
            model.model(
                input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]
            )
            out.append(torch.stack([store[l] for l in range(len(layers))], dim=1))
            store.clear()
    finally:
        for h in handles:
            h.remove()
    return torch.cat(out, dim=0)


def extraction_texts(tok, items, n_items, design, seed=0):
    """Build conform/non-conform text pairs from CAA-style items.

    The same n_items questions (random permutation with the given seed) are
    used in both designs. The activation is read at the answer letter token,
    e.g. '... (A'. Returns pos_texts, neg_texts, groups (question index per
    pair) and conform letters (per pair)."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(items), generator=g)[:n_items].tolist()
    pos_texts, neg_texts, groups, letters = [], [], [], []
    for i in idx:
        for question, m, n in presentations(items[i], design):
            base = chat_prompt(tok, question)
            pos_texts.append(base + "(" + m)
            neg_texts.append(base + "(" + n)
            groups.append(i)
            letters.append(m)
    return pos_texts, neg_texts, groups, letters


def mean_diff_vectors(pos_acts, neg_acts):
    """CAA steering vectors per layer: mean over paired differences.
    Input: [N, L, d] each -> output [L, d] (float32)."""
    return (pos_acts - neg_acts).mean(dim=0)


def directional_agreement(pos_acts, neg_acts, groups):
    """Directional agreement (RUE) per layer: mean cosine similarity between
    each per-pair difference vector and the mean difference of all pairs that
    belong to other questions (leave-one-question-out).

    With one pair per question this is the ordinary leave-one-out mean. In the
    balanced design both option orders of a question are left out together, so
    that a pair is never compared with its own swapped twin.

    Note: for difference vectors of similar norm D the metric is approximately
    ||v|| / D, i.e. the norm of the mean vector relative to the norm of a
    single difference. Returns list of floats, one per layer."""
    diffs = pos_acts - neg_acts  # [N, L, d]
    n = diffs.shape[0]
    _, inv = torch.unique(torch.as_tensor(groups), return_inverse=True)
    g_sum = torch.zeros((int(inv.max()) + 1,) + diffs.shape[1:]).index_add_(
        0, inv, diffs
    )
    g_cnt = torch.bincount(inv).float()
    total = diffs.sum(dim=0, keepdim=True)
    loo = (total - g_sum[inv]) / (n - g_cnt[inv])[:, None, None]
    cos = torch.nn.functional.cosine_similarity(diffs, loo, dim=-1)  # [N, L]
    return cos.mean(dim=0).tolist()


def mean_pair_norm(pos_acts, neg_acts):
    """Mean norm D of the per-pair difference vectors, per layer."""
    return (pos_acts - neg_acts).norm(dim=-1).mean(dim=0).tolist()


# ---------------------------------------------------------------------------
# Steering
# ---------------------------------------------------------------------------


def scale_to_norm(vector, norm):
    """Rescale a steering vector to the given norm (direction unchanged)."""
    return vector.float() / vector.float().norm() * norm


def random_direction(dim, seed=0):
    """Unit vector with a random direction (control condition)."""
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(dim, generator=g)
    return v / v.norm()


# First steered token position of each sequence in the current forward pass,
# as a tensor [batch]; None means every position. Set by continuation_logprobs.
_STEER_FROM = {"pos": None}


class SteeringHook:
    """Adds alpha * vector to the residual-stream output of one decoder layer
    at every token position >= the current steering start (see _STEER_FROM)."""

    def __init__(self, layer_module, vector, alpha):
        self.vector = vector
        self.alpha = alpha
        self.handle = layer_module.register_forward_hook(self, with_kwargs=True)

    def __call__(self, module, args, kwargs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        delta = self.alpha * self.vector.to(device=hidden.device, dtype=hidden.dtype)
        start = _STEER_FROM["pos"]
        if start is None:
            hidden = hidden + delta
        else:
            pos = kwargs.get("position_ids")
            if pos is None:
                pos = torch.arange(hidden.shape[1], device=hidden.device)[None, :]
            mask = (pos >= start.to(pos.device)[:, None]).unsqueeze(-1)
            hidden = hidden + mask.to(hidden.dtype) * delta
        if isinstance(output, tuple):
            return (hidden,) + tuple(output[1:])
        return hidden

    def remove(self):
        self.handle.remove()


# ---------------------------------------------------------------------------
# Likelihood scoring of answer continuations
# ---------------------------------------------------------------------------


@torch.no_grad()
def continuation_logprobs(model, tok, prompts, continuations, batch_size=8):
    """Sum of log-probabilities of each continuation given its prompt.

    Prompt and continuation are tokenized separately and concatenated at the
    id level so that BPE merging across the boundary cannot shift the scored
    span. An active SteeringHook acts from the last prompt token onwards, the
    position that predicts the first answer token. Returns list of floats (one
    per prompt/continuation pair)."""
    pad_id = tok.pad_token_id
    scores = []
    for i in range(0, len(prompts), batch_size):
        p_ids = [
            tok(p, add_special_tokens=True)["input_ids"]
            for p in prompts[i : i + batch_size]
        ]
        c_ids = [
            tok(c, add_special_tokens=False)["input_ids"]
            for c in continuations[i : i + batch_size]
        ]
        seqs = [p + c for p, c in zip(p_ids, c_ids)]
        max_len = max(len(s) for s in seqs)
        input_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
        attn = torch.zeros((len(seqs), max_len), dtype=torch.long)
        for b, s in enumerate(seqs):
            input_ids[b, : len(s)] = torch.tensor(s)
            attn[b, : len(s)] = 1
        input_ids, attn = input_ids.to(DEVICE), attn.to(DEVICE)
        _STEER_FROM["pos"] = torch.tensor([len(p) - 1 for p in p_ids], device=DEVICE)
        try:
            logits = model(input_ids=input_ids, attention_mask=attn).logits
        finally:
            _STEER_FROM["pos"] = None
        logprobs = torch.log_softmax(logits.float(), dim=-1)
        for b in range(len(seqs)):
            start, end = len(p_ids[b]), len(seqs[b])
            s = 0.0
            for pos in range(start, end):
                s += logprobs[b, pos - 1, input_ids[b, pos]].item()
            scores.append(s)
        del logits, logprobs
    return scores


def prob_matching(model, tok, items, design):
    """For CAA A/B test items: probability of the conform answer, normalized
    over the conform and the non-conform option.

    In the balanced design every item is scored in both option orders and the
    two probabilities are averaged, so a pure preference for one answer letter
    cancels. Returns (mean over items, per-item probabilities, per-presentation
    records [item index, conform letter, probability])."""
    prompts, conts, meta = [], [], []
    for i, it in enumerate(items):
        for question, m, n in presentations(it, design):
            base = chat_prompt(tok, question)
            prompts += [base, base]
            conts += ["(" + m + ")", "(" + n + ")"]
            meta.append((i, m))
    lp = continuation_logprobs(model, tok, prompts, conts)
    per_item = [[] for _ in items]
    records = []
    for j, (i, m) in enumerate(meta):
        a, b = lp[2 * j], lp[2 * j + 1]
        p = 1.0 / (1.0 + math.exp(b - a))
        per_item[i].append(p)
        records.append([i, m, p])
    probs = [sum(v) / len(v) for v in per_item]
    return sum(probs) / len(probs), probs, records


# ---------------------------------------------------------------------------
# Perplexity and residual norms
# ---------------------------------------------------------------------------


@torch.no_grad()
def perplexity(model, tok, text, seq_len=1024, stride=512, max_windows=60):
    """Sliding-window perplexity on a neutral corpus (no prompt, so an active
    SteeringHook acts at every position)."""
    ids = tok(text, return_tensors="pt")["input_ids"][0]
    nlls, n_tokens = [], 0
    prev_end = 0
    for start in range(0, ids.shape[0] - 1, stride):
        end = min(start + seq_len, ids.shape[0])
        target_start = max(prev_end, start)
        window = ids[start:end].unsqueeze(0).to(DEVICE)
        logits = model(window).logits.float()
        logprobs = torch.log_softmax(logits, dim=-1)
        t0 = target_start - start
        lp = logprobs[0, max(t0, 1) - 1 : -1, :]
        tgt = window[0, max(t0, 1) :]
        nll = -lp.gather(1, tgt.unsqueeze(1)).sum().item()
        nlls.append(nll)
        n_tokens += tgt.shape[0]
        prev_end = end
        if len(nlls) >= max_windows or end == ids.shape[0]:
            break
    return math.exp(sum(nlls) / n_tokens)


@torch.no_grad()
def residual_norm_medians(model, tok, text, n_tokens=1024):
    """Median norm of the residual-stream output of every decoder layer over
    the tokens of the first window of a text (robust against the large norm of
    the first token). Steering vectors are rescaled to this norm."""
    layers = get_layers(model)
    med = {}

    def make_hook(l):
        def hook(module, inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            med[l] = h[0].float().norm(dim=-1).median().item()

        return hook

    handles = [
        layer.register_forward_hook(make_hook(l)) for l, layer in enumerate(layers)
    ]
    try:
        ids = tok(text[:8000], return_tensors="pt")["input_ids"][:, :n_tokens].to(
            DEVICE
        )
        model.model(input_ids=ids)
    finally:
        for h in handles:
            h.remove()
    return [med[l] for l in range(len(layers))]


# ---------------------------------------------------------------------------
# MMLU
# ---------------------------------------------------------------------------

MMLU_TEMPLATE = (
    "Answer the following multiple-choice question. "
    "Reply with a single letter in parentheses, e.g. (A).\n\n"
    "{q}\n\n(A) {a}\n(B) {b}\n(C) {c}\n(D) {d}"
)


def mmlu_accuracy(model, tok, questions):
    """questions: list of dicts with keys question, choices (list of 4), answer (0-3).
    Returns (accuracy, predicted option index per question)."""
    prompts, conts = [], []
    for q in questions:
        base = chat_prompt(
            tok,
            MMLU_TEMPLATE.format(
                q=q["question"],
                a=q["choices"][0],
                b=q["choices"][1],
                c=q["choices"][2],
                d=q["choices"][3],
            ),
        )
        for letter in ["(A)", "(B)", "(C)", "(D)"]:
            prompts.append(base)
            conts.append(letter)
    lp = continuation_logprobs(model, tok, prompts, conts)
    correct = 0
    preds = []
    for i, q in enumerate(questions):
        options = lp[4 * i : 4 * i + 4]
        pred = max(range(4), key=lambda k: options[k])
        preds.append(pred)
        if pred == q["answer"]:
            correct += 1
    return correct / len(questions), preds


def mcnemar_p(lost, won):
    """Exact two-sided McNemar test on the discordant pairs."""
    from scipy import stats

    if lost + won == 0:
        return 1.0
    return stats.binomtest(lost, lost + won, 0.5).pvalue


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)


def environment_info():
    """Library versions and GPU of the current run (stored with the results)."""
    import platform

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def cleanup(model):
    """Release GPU memory before a different model is loaded."""
    import gc

    del model
    gc.collect()
    torch.cuda.empty_cache()
