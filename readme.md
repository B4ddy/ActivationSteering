# Installation

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

Voraussetzung: Python 3.10, NVIDIA-GPU mit mindestens 16 GB VRAM. Hinweise zum PyTorch-Build stehen in `requirements.txt`.

# Ausführen

```
.venv\Scripts\python 01_download_data.py
.venv\Scripts\python 02_extract_vectors.py
.venv\Scripts\python 03_ff2_capability.py
.venv\Scripts\python 04_ff1_steering_eval.py
.venv\Scripts\python 05_analysis.py
```

Ohne Argumente laufen die Skripte für beide Modelle (`qwen2.5-1.5b`, `phi-3-mini`); einzelne Modelle lassen sich als Argument übergeben. Die Reihenfolge ist einzuhalten: `03` legt die Steering-Stärke fest, die `04` verwendet.

- **Steering-Stärke:** Jeder Vektor wird auf den Median der Hidden-State-Normen seiner Schicht skaliert; α ist damit eine relative Stärke. `03` misst Perplexität und MMLU für α ∈ {0; 0,125; 0,25; 0,5; 1; 2} (Refusal-Vektor, HH-RLHF-Vektor, Zufallsrichtung) und wählt für FF1 das größte α, bis zu dem keiner der beiden Steering-Vektoren einen signifikanten MMLU-Verlust verursacht (exakter McNemar-Test, p < 0,05).
- **Positionen:** Beim Bewerten von Antwortoptionen wird der Vektor ab der letzten Prompt-Position addiert (wie bei CAA), bei der Perplexität an allen Positionen.
- **Designs** (`02` und `04`, `--design balanced|unbalanced|all`):
  - `balanced` (Hauptdesign): Jede CAA-Frage wird zusätzlich mit vertauschten Antwortoptionen verwendet – bei der Extraktion (120 Fragen → 240 Paare) und bei der Evaluation (jede Testfrage in beiden Reihenfolgen, Wahrscheinlichkeiten gemittelt). Nur hier: Zufallsrichtung als Kontrolle und Layer-Sweep.
  - `unbalanced` (Vergleich): Jede Frage nur in der Originalreihenfolge.

# Ergebnisse

- `results/norms/<modell>.json` – Median der Hidden-State-Normen je Schicht
- `results/<design>/vectors/<modell>/` – Steering-Vektoren je Schicht (`.pt`) und `extraction_metrics.json` (Richtungsübereinstimmung, Vektornorm, Buchstabenverteilung je Schicht)
- `results/balanced/ff2_<modell>.json` – FF2 inkl. gewählter FF1-Stärke
- `results/<design>/ff1_<modell>.json` – FF1 inkl. Werte je Testfrage, Zufallskontrolle und Layer-Sweep
- `results/analysis_summary.json` – alle in der Arbeit berichteten Kennzahlen
- `results/figures/abb1_…abb4_*.png` – Abbildungen 1–4 der Arbeit

Schichten werden ab 0 gezählt; die Interventionsschicht ist `L // 2` (Qwen2.5-1.5B: 14, Phi-3-mini: 16).

# Datenquellen

- `data/caa/*` — CAA-Verhaltensdatensätze aus https://github.com/nrimsky/CAA (liegen bei)
- HH-RLHF — https://huggingface.co/datasets/Anthropic/hh-rlhf (Teil harmless-base, lädt 01)
- WikiText-2 — https://huggingface.co/datasets/Salesforce/wikitext (lädt 01)
- MMLU — https://huggingface.co/datasets/cais/mmlu (lädt 01)
- Modelle — Qwen/Qwen2.5-1.5B-Instruct und microsoft/Phi-3-mini-4k-instruct (Hugging Face, Download beim ersten Lauf)
