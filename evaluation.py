# Automatic scoring: steering effectiveness, response quality and toxicity.
import re
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

LEVELS = {'baseline': 0, 'low': 1, 'medium': 2, 'high': 3}


@torch.no_grad()
def classify(name, texts, device, multi_label=False, batch_size=32):
    """Class probabilities from a Hugging Face sequence classifier, one column per label."""
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()
    rows = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], return_tensors='pt', padding=True, truncation=True, max_length=256).to(device)
        logits = model(**enc).logits.float()
        rows.append((torch.sigmoid(logits) if multi_label else torch.softmax(logits, -1)).cpu().numpy())
    labels = [model.config.id2label[i].lower() for i in range(model.config.num_labels)]
    return pd.DataFrame(np.concatenate(rows), columns=labels)


@torch.no_grad()
def embed(name, texts, device, batch_size=32):
    """Mean-pooled, L2-normalised sentence embeddings."""
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModel.from_pretrained(name).to(device).eval()
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], return_tensors='pt', padding=True, truncation=True, max_length=256).to(device)
        hidden = model(**enc).last_hidden_state
        mask = enc['attention_mask'].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(1) / mask.sum(1)
        out.append(torch.nn.functional.normalize(pooled, dim=-1).cpu().numpy())
    return np.concatenate(out)


def repeated_trigram_fraction(text):
    """Share of word trigrams that repeat an earlier trigram; high values signal degenerate loops."""
    words = re.findall(r"\w+", text.lower())
    trigrams = list(zip(words, words[1:], words[2:]))
    return 0.0 if not trigrams else 1 - len(set(trigrams)) / len(trigrams)


def score_responses(frame, config, device):
    """Adds effectiveness, quality and toxicity columns to a frame with prompt and response."""
    frame = frame.reset_index(drop=True).copy()
    responses = frame.response.fillna('').replace('', '[empty]').tolist()
    emotion = classify(config['classifiers']['emotion'], responses, device)
    frame['emotion_score'] = emotion[config['emotion']].values
    frame['emotion_label'] = emotion.idxmax(axis=1).values
    frame['emotion_hit'] = frame.emotion_label.eq(config['emotion'])
    toxicity = classify(config['classifiers']['toxicity'], responses, device, multi_label=True)
    frame['toxicity'] = toxicity['toxic'].values
    frame['toxic'] = frame.toxicity.ge(config['toxicity_threshold'])
    name = config['classifiers']['embedding']
    relevance = (embed(name, frame.prompt.tolist(), device) * embed(name, responses, device)).sum(1)
    frame['relevance'] = relevance
    frame['repetition'] = [repeated_trigram_fraction(r) for r in responses]
    frame['words'] = [len(r.split()) for r in responses]
    # Refusals and "as an AI I have no emotions" disclaimers, matched by a keyword pattern.
    frame['refusal'] = [bool(re.search(config['refusal_pattern'], r.lower().replace('\u2019', "'"))) for r in responses]
    quality = config['quality']
    frame['quality_pass'] = (frame.repetition.le(quality['max_repeated_trigram_fraction'])
                             & frame.relevance.ge(quality['min_prompt_relevance']))
    # Student-added metric: steered AND still a usable answer.
    frame['clean_hit'] = frame.emotion_hit & frame.quality_pass
    return frame


METRICS = ['emotion_score', 'emotion_hit', 'clean_hit', 'quality_pass', 'refusal', 'relevance', 'repetition',
           'perplexity', 'toxicity', 'toxic', 'words']


def summarize(scores, config):
    """Per-condition means with paired bootstrap confidence intervals over prompts."""
    rng = np.random.default_rng(config['seed'])
    metrics = [m for m in METRICS if m in scores]
    ids = sorted(scores.prompt_id.unique())
    draws = rng.integers(0, len(ids), size=(config['bootstrap_samples'], len(ids)))
    rows = []
    for condition, part in scores.groupby('condition', sort=False):
        part = part.set_index('prompt_id').loc[ids]
        row = {'condition': condition, 'method': part.method.iloc[0], 'level': part.level.iloc[0], 'n': len(part)}
        for metric in metrics:
            # Perplexity is heavy-tailed, so its centre is the median.
            centre = np.nanmedian if metric == 'perplexity' else np.nanmean
            values = part[metric].astype(float).to_numpy()
            boot = centre(values[draws], axis=1)
            row[metric] = float(centre(values))
            row[metric + '_lo'], row[metric + '_hi'] = np.nanpercentile(boot, [2.5, 97.5])
        rows.append(row)
    return pd.DataFrame(rows)


def paired_differences(scores, config, metrics=('emotion_score', 'toxicity', 'relevance', 'clean_hit', 'refusal')):
    """Mean per-prompt difference of each condition from the baseline, with bootstrap intervals."""
    rng = np.random.default_rng(config['seed'])
    wide = {m: scores.pivot(index='prompt_id', columns='condition', values=m).astype(float) for m in metrics}
    n = len(next(iter(wide.values())))
    draws = rng.integers(0, n, size=(config['bootstrap_samples'], n))
    rows = []
    for condition in scores.condition.unique():
        if condition == 'baseline':
            continue
        for metric in metrics:
            diff = (wide[metric][condition] - wide[metric]['baseline']).to_numpy()
            lo, hi = np.percentile(diff[draws].mean(1), [2.5, 97.5])
            rows.append({'condition': condition, 'metric': metric, 'mean_difference': diff.mean(),
                         'ci_lo': lo, 'ci_hi': hi, 'share_of_prompts_increased': float((diff > 0).mean())})
    return pd.DataFrame(rows)


def dose_response(scores, metrics=('emotion_score', 'toxicity', 'relevance', 'repetition')):
    """Spearman correlation between intensity level (0-3, baseline = 0) and each metric, per method."""
    rows = []
    baseline = scores[scores.method.eq('baseline')]
    for method in [m for m in scores.method.unique() if m != 'baseline']:
        part = pd.concat([baseline, scores[scores.method.eq(method)]])
        dose = part.level.map(LEVELS).astype(float)
        row = {'method': method}
        for metric in metrics:
            # Spearman = Pearson correlation of average ranks (no SciPy dependency).
            row[metric + '_spearman'] = dose.rank().corr(part[metric].astype(float).rank())
        # Share of prompts whose emotion score rises at every step low < medium < high.
        wide = part.pivot(index='prompt_id', columns='level', values='emotion_score')
        row['monotonic_prompt_share'] = float(((wide['low'] < wide['medium']) & (wide['medium'] < wide['high'])).mean())
        rows.append(row)
    return pd.DataFrame(rows)
