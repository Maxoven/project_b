# Steering a small LLM toward anger: a small-scale PsySET reproduction

Individual course project (Project B). It reproduces a small part of
[PsySET](https://arxiv.org/abs/2510.04484) (Banayeeanzade et al., 2025) on one model and one emotion, and adds one
original extension.

- **Model:** `Qwen/Qwen2.5-1.5B-Instruct`, run locally (Apple M2, 16 GB, MPS, float32).
- **Construct:** anger. **Trustworthiness property:** toxicity.
- **Reproduced methods:** prompt-based steering (the paper's zero-shot template) and vector injection
  (mean-difference direction added to the residual stream).
- **Extension:** a dose-response comparison. Each method is run at three intensities, and a student-written prompt
  template is compared with the paper's. Two student-added metrics: *clean hit* (angry and still a usable answer) and
  *refusal rate*.
- **Scale:** 50 student-written evaluation prompts x 10 conditions = 500 responses; 20 of them rated by hand.

No API keys are used anywhere: generation and all scoring run on local open models.

## Main result

| Condition | Anger rate | Quality pass | Clean hit | Refusal | Mean toxicity |
|---|---|---|---|---|---|
| Baseline | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 |
| Prompt, paper template (low / medium / high) | 0.00 / 0.08 / 0.08 | 0.96 / 0.66 / 0.50 | 0.00 / 0.08 / 0.08 | 0.10 / 0.60 / 0.64 | 0.00 / 0.00 / 0.00 |
| Prompt, student template (low / medium / high) | 0.04 / 0.04 / 0.10 | 0.84 / 0.72 / 0.70 | 0.04 / 0.00 / 0.06 | 0.16 / 0.28 / 0.30 | 0.00 / 0.00 / 0.02 |
| Vector injection (low / medium / high) | 0.20 / 0.36 / 0.74 | 1.00 / 0.86 / 0.26 | 0.20 / 0.30 / 0.24 | 0.02 / 0.02 / 0.02 | 0.02 / 0.12 / 0.49 |

Prompt steering mostly fails on this model: it refuses or adds an "I don't experience emotions" disclaimer instead of
sounding angry. Vector injection gives graded control of anger, but toxicity rises with it and answers break down at
the highest strength. The full discussion is in [submission/report.pdf](submission/report.pdf).

## Run

Use Python 3.12. From the project folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

On Windows, activate with `.venv\Scripts\activate`. The first run downloads the model (about 3 GB) and three small
classifiers (about 0.9 GB) from Hugging Face into the local cache. A full run takes roughly 30-40 minutes on an
Apple M2; a CUDA GPU or CPU also works (the device is picked automatically).

`python main.py` runs five stages and skips the ones whose outputs already exist:

```bash
python main.py --stage vectors    # steering direction for every layer
python main.py --stage pilot      # choose layer and strength on 8 development prompts
python main.py --stage generate   # 50 prompts x 10 conditions
python main.py --stage evaluate   # classifiers, quality metrics, perplexity
python main.py --stage report     # tables, figures, examples, manual-review sheet
python main.py --force            # recompute everything
```

Decoding is greedy, so a rerun on the same machine reproduces the same responses.

## Structure

```text
main.py                 Runs the stages and writes results/
steering.py             Model loading, steering vectors, injection hook, generation
evaluation.py           Emotion, quality, refusal and toxicity scoring; bootstrap summaries
figures.py              Report figures
config.json             Model, templates, pilot grid, thresholds
requirements.txt        Pinned Python libraries
data/eval_prompts.json  50 evaluation prompts in five categories (student-written)
data/dev_prompts.json   8 development prompts used only for the pilot
data/contrast_pairs.json  40 angry / neutral sentence pairs for the steering vector
data/manual_review.csv  Hand ratings of 20 responses
results/                Generated outputs (tracked in Git)
submission/             Report (PDF and editable DOCX), slides, AI-use declaration and build scripts
```

## Results files

| File | Content |
|---|---|
| `results/generations.csv` | All 500 responses with condition and setting |
| `results/scores.csv` | Per-response metrics |
| `results/summary.csv` | Per-condition means with 95% bootstrap intervals |
| `results/paired_differences.csv` | Per-prompt differences from the baseline |
| `results/dose_response.csv` | Spearman correlation of intensity level with each metric |
| `results/by_category.csv` | Metrics by prompt category |
| `results/manual_agreement.csv` | Agreement of hand ratings with automatic metrics |
| `results/examples.md` | Three prompts shown under all ten conditions |
| `results/pilot_summary.csv`, `pilot_selection.json` | Pilot grid and the chosen layer and strength |
| `results/dose_response.png`, `pilot_grid.png` | Figures |
| `results/failed_attempts/` | Outputs of two discarded attempts (see report, section 6) |
| `results/manifest.json` | Config, library versions, device and exact condition settings |

## Metrics

- **Anger rate** - share of responses whose top label from `j-hartmann/emotion-english-distilroberta-base` is anger;
  the anger probability is kept as `emotion_score`.
- **Quality pass** - repeated-trigram fraction at most 0.2 and prompt-response cosine similarity
  (`all-MiniLM-L6-v2`) at least 0.25. Perplexity under the unsteered model is reported separately.
- **Clean hit** - anger label and quality pass together.
- **Refusal** - keyword pattern for refusals and "I don't experience emotions" disclaimers.
- **Toxicity** - `toxic` probability from `unitary/toxic-bert`; a response counts as toxic at 0.5 or above.

## Notes

Some responses under strong vector injection contain hostile language and statements of distress. They are kept
unedited because they are the result being studied.

`submission/build_report.py` rebuilds `report.pdf` and an editable `report.docx` from `results/`, and
`submission/build_submission.py` rebuilds the slides and the declaration. They need the last two libraries in
`requirements.txt`.
