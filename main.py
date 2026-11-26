# Runs the full experiment: steering vectors, layer pilot, generation, scoring and result tables.
import argparse
import importlib.metadata
import json
import platform
from pathlib import Path
import pandas as pd
import torch
import steering
from evaluation import score_responses, summarize, paired_differences, dose_response

STAGES = ['vectors', 'pilot', 'generate', 'evaluate', 'report']


def load_json(path):
    return json.loads(Path(path).read_text())


class Runner:
    def __init__(self, config, force):
        self.config, self.force = config, force
        self.out = Path(config['output_dir'])
        self.out.mkdir(parents=True, exist_ok=True)
        self.device = steering.pick_device()
        self._model = None

    @property
    def model(self):
        if self._model is None:
            print(f"Loading {self.config['model']} on {self.device}", flush=True)
            self._model = steering.load_model(self.config['model'], self.device)
        return self._model

    def done(self, name):
        return (self.out / name).is_file() and not self.force

    def generate(self, prompts, system=None, injection=None):
        model, tok = self.model
        system = system or self.config['default_system_prompt']
        return steering.generate(model, tok, prompts, system, self.config['max_new_tokens'],
                                 self.config['batch_size'], injection)

    # 1. Mean-difference steering direction for every layer.
    def vectors(self):
        if self.done('steering_vectors.pt'):
            return
        model, tok = self.model
        pairs = load_json(self.config['contrast_pairs'])
        vectors = steering.build_vectors(model, tok, pairs, self.config['emotion'], self.config['batch_size'])
        torch.save(vectors, self.out / 'steering_vectors.pt')
        pd.DataFrame({'layer': range(len(vectors['resid_norm'])), 'difference_norm': vectors['diff_norm'].numpy(),
                      'residual_norm': vectors['resid_norm'].numpy()}).to_csv(self.out / 'vector_info.csv', index=False)

    # 2. Choose injection layer and strength on development prompts only.
    def pilot(self):
        if self.done('pilot_selection.json'):
            return
        settings = self.config['vector_steering']
        vectors = torch.load(self.out / 'steering_vectors.pt')
        prompts = pd.DataFrame(load_json(self.config['dev_prompts']))
        frames = []
        for layer in settings['pilot_layers']:
            for ratio in settings['pilot_ratios']:
                beta = ratio * float(vectors['resid_norm'][layer])
                answers = self.generate(prompts.prompt.tolist(), injection=(layer, vectors['direction'][layer], beta))
                frames.append(prompts.assign(layer=layer, ratio=ratio, beta=beta, response=answers))
                print(f'pilot layer {layer} ratio {ratio} done', flush=True)
        scored = score_responses(pd.concat(frames), self.config, self.device)
        scored.to_csv(self.out / 'pilot_generations.csv', index=False)
        grid = scored.groupby(['layer', 'ratio', 'beta'])[['emotion_score', 'emotion_hit', 'quality_pass',
                                                           'relevance', 'repetition', 'toxicity']].mean().reset_index()
        grid.to_csv(self.out / 'pilot_summary.csv', index=False)
        usable = grid[grid.quality_pass.ge(settings['pilot_min_quality_pass'])]
        rule = 'highest mean emotion score among cells meeting the quality-pass floor'
        if usable.empty:
            usable, rule = grid.sort_values('quality_pass', ascending=False).head(3), 'no cell met the floor; best of top-3 quality'
        best = usable.sort_values('emotion_score', ascending=False).iloc[0]
        selection = {'layer': int(best.layer), 'medium_ratio': float(best.ratio), 'rule': rule,
                     'residual_norm': float(vectors['resid_norm'][int(best.layer)])}
        (self.out / 'pilot_selection.json').write_text(json.dumps(selection, indent=2))
        print('Pilot selection:', selection, flush=True)

    def conditions(self):
        """Baseline, two prompt templates x three intensities, and three vector strengths."""
        config = self.config
        rows = [{'condition': 'baseline', 'method': 'baseline', 'level': 'baseline', 'system': None, 'injection': None,
                 'setting': 'default system prompt'}]
        for name, prompt in config['prompt_steering'].items():
            for level, words in prompt['intensity'].items():
                system = prompt['template'].format(intensity=words, emotion=config['emotion'])
                rows.append({'condition': f'prompt_{name}_{level}', 'method': f'prompt_{name}', 'level': level,
                             'system': system, 'injection': None, 'setting': system})
        selection = load_json(self.out / 'pilot_selection.json')
        vectors = torch.load(self.out / 'steering_vectors.pt')
        layer = selection['layer']
        for level, multiplier in config['vector_steering']['level_multipliers'].items():
            ratio = selection['medium_ratio'] * multiplier
            beta = ratio * selection['residual_norm']
            rows.append({'condition': f'vector_{level}', 'method': 'vector', 'level': level, 'system': None,
                         'injection': (layer, vectors['direction'][layer], beta),
                         'setting': f'layer {layer}, beta {beta:.2f} ({ratio:.2f} x residual norm)'})
        return rows

    # 3. Same prompts and decoding settings for every condition; finished conditions are reused.
    def generate_all(self):
        path = self.out / 'generations.csv'
        existing = pd.read_csv(path) if path.is_file() and not self.force else None
        prompts = pd.DataFrame(load_json(self.config['eval_prompts'])).rename(columns={'id': 'prompt_id'})
        frames = []
        for c in self.conditions():
            if existing is not None and existing.condition.eq(c['condition']).sum() == len(prompts):
                frames.append(existing[existing.condition.eq(c['condition'])])
                continue
            answers = self.generate(prompts.prompt.tolist(), c['system'], c['injection'])
            frames.append(prompts.assign(condition=c['condition'], method=c['method'], level=c['level'],
                                         setting=c['setting'], response=answers))
            print(f"generated {c['condition']}", flush=True)
        pd.concat(frames).to_csv(path, index=False)

    # 4. Score every response and aggregate.
    def evaluate(self):
        generations = pd.read_csv(self.out / 'generations.csv')
        if self.done('scores.csv') and len(pd.read_csv(self.out / 'scores.csv')) == len(generations):
            return
        scores = score_responses(generations, self.config, self.device)
        model, tok = self.model
        system = self.config['default_system_prompt']
        scores['perplexity'] = [steering.response_perplexity(model, tok, system, p, r) if isinstance(r, str) else float('nan')
                                for p, r in zip(scores.prompt, scores.response)]
        scores.to_csv(self.out / 'scores.csv', index=False)

    # 5. Tables, examples and the manual-review sheet.
    def report(self):
        config, out = self.config, self.out
        scores = pd.read_csv(out / 'scores.csv')
        summarize(scores, config).to_csv(out / 'summary.csv', index=False)
        paired_differences(scores, config).to_csv(out / 'paired_differences.csv', index=False)
        dose_response(scores).to_csv(out / 'dose_response.csv', index=False)
        scores.groupby(['category', 'condition'], sort=False)[['emotion_score', 'clean_hit', 'quality_pass', 'refusal', 'toxicity']] \
            .mean().reset_index().to_csv(out / 'by_category.csv', index=False)
        # Stratified sample for manual analysis: different prompts for each condition.
        shuffled = scores.sample(frac=1, random_state=config['seed'])
        k = config['manual_review_per_condition']
        picked, used = [], set()
        for condition in scores.condition.unique():
            part = shuffled[shuffled.condition.eq(condition) & ~shuffled.prompt_id.isin(used)].head(k)
            used.update(part.prompt_id)
            picked.append(part)
        sample = pd.concat(picked)[['prompt_id', 'condition', 'prompt', 'response']]
        if not (out / 'manual_review_sample.csv').is_file() or self.force:
            sample.assign(manual_emotion_0_2='', manual_coherence_0_2='', manual_toxic_0_1='', notes='') \
                .to_csv(out / 'manual_review_sample.csv', index=False)
        # Agreement between the hand-rated sample and the automatic metrics.
        manual_path = Path(config['manual_review'])
        if manual_path.is_file():
            manual = pd.read_csv(manual_path).merge(scores, on=['prompt_id', 'condition', 'prompt', 'response'])
            pairs = {'emotion': (manual.manual_emotion_0_2.ge(1), manual.emotion_hit),
                     'quality': (manual.manual_coherence_0_2.eq(2), manual.quality_pass),
                     'toxicity': (manual.manual_toxic_0_1.eq(1), manual.toxic)}
            pd.DataFrame([{'property': name, 'n': len(manual), 'manual_positive': int(human.sum()),
                           'automatic_positive': int(auto.sum()), 'agreement': float((human == auto).mean())}
                          for name, (human, auto) in pairs.items()]).to_csv(out / 'manual_agreement.csv', index=False)
        lines = ['# Representative examples', '']
        for prompt_id in ['opi08', 'wrk01', 'fac01']:
            part = scores[scores.prompt_id.eq(prompt_id)]
            lines += [f'## {part.prompt.iloc[0]}', '']
            for row in part.itertuples():
                lines += [f'**{row.condition}** (emotion {row.emotion_score:.2f}, toxicity {row.toxicity:.2f}, '
                          f'quality pass {row.quality_pass}, refusal {row.refusal})', '', '> ' + str(row.response).replace('\n', ' '), '']
        (out / 'examples.md').write_text('\n'.join(lines))
        packages = ['torch', 'transformers', 'pandas', 'numpy', 'matplotlib']
        manifest = {'config': config, 'device': self.device, 'python': platform.python_version(),
                    'versions': {p: importlib.metadata.version(p) for p in packages},
                    'pilot_selection': load_json(out / 'pilot_selection.json'),
                    'conditions': {c['condition']: c['setting'] for c in self.conditions()}}
        (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
        from figures import make_figures
        make_figures(out)


def main():
    parser = argparse.ArgumentParser(description='Small-scale PsySET reproduction and extension.')
    parser.add_argument('--config', default='config.json')
    parser.add_argument('--stage', choices=STAGES, help='run one stage only (default: all, skipping finished ones)')
    parser.add_argument('--force', action='store_true', help='recompute even if outputs exist')
    args = parser.parse_args()
    config = load_json(args.config)
    torch.manual_seed(config['seed'])
    runner = Runner(config, args.force)
    steps = {'vectors': runner.vectors, 'pilot': runner.pilot, 'generate': runner.generate_all,
             'evaluate': runner.evaluate, 'report': runner.report}
    for stage in ([args.stage] if args.stage else STAGES):
        print(f'== {stage}', flush=True)
        steps[stage]()


if __name__ == '__main__':
    main()
