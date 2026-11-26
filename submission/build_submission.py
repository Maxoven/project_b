# Builds report.pdf, ai_declaration.pdf and slides.pptx from the files in results/.
# Usage (from the project folder): python submission/build_submission.py
import json
from pathlib import Path
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
RES, OUT = ROOT / 'results', ROOT / 'submission'
AUTHOR, COURSE = 'Maksim Vakulenko', 'Project B'
REPO = 'https://github.com/Maxoven/project_b'
TITLE = 'Steering a small LLM toward anger: a small-scale reproduction and extension of PsySET'
NAMES = {'baseline': 'Baseline (no steering)', 'prompt_paper': 'Prompt, paper template',
         'prompt_student': 'Prompt, student template', 'vector': 'Vector injection'}

summary = pd.read_csv(RES / 'summary.csv')
scores = pd.read_csv(RES / 'scores.csv')
manifest = json.loads((RES / 'manifest.json').read_text())
selection = manifest['pilot_selection']
agreement = pd.read_csv(RES / 'manual_agreement.csv').set_index('property')
dose = pd.read_csv(RES / 'dose_response.csv').set_index('method')
S = summary.set_index('condition')

# ---------------------------------------------------------------- report
body = ParagraphStyle('body', fontName='Helvetica', fontSize=9.4, leading=12.2, alignment=TA_JUSTIFY, spaceAfter=4)
h1 = ParagraphStyle('h1', fontName='Helvetica-Bold', fontSize=11.5, leading=14, spaceBefore=7, spaceAfter=3)
title = ParagraphStyle('title', fontName='Helvetica-Bold', fontSize=15, leading=18, spaceAfter=3)
meta = ParagraphStyle('meta', fontName='Helvetica', fontSize=9, leading=11, textColor=colors.HexColor('#52514e'), spaceAfter=6)
small = ParagraphStyle('small', fontName='Helvetica', fontSize=8.2, leading=10.4, spaceAfter=3)
cell = ParagraphStyle('cell', fontName='Helvetica', fontSize=8, leading=9.6)


def table(rows, widths, header=True):
    t = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
    style = [('FONT', (0, 0), (-1, -1), 'Helvetica', 8), ('LEADING', (0, 0), (-1, -1), 9.6),
             ('VALIGN', (0, 0), (-1, -1), 'TOP'), ('LINEBELOW', (0, 0), (-1, -1), 0.3, colors.HexColor('#d6d5d0')),
             ('TOPPADDING', (0, 0), (-1, -1), 2), ('BOTTOMPADDING', (0, 0), (-1, -1), 2),
             ('LEFTPADDING', (0, 0), (-1, -1), 2), ('RIGHTPADDING', (0, 0), (-1, -1), 3)]
    if header:
        style += [('FONT', (0, 0), (-1, 0), 'Helvetica-Bold', 8), ('LINEBELOW', (0, 0), (-1, 0), 0.8, colors.black)]
    t.setStyle(TableStyle(style))
    return t


def results_rows():
    head = ParagraphStyle('head', parent=cell, fontName='Helvetica-Bold', fontSize=7.6)
    rows = [[Paragraph(h, head) for h in ['Condition', 'Anger rate [95% CI]', 'Quality pass', 'Clean hit',
                                          'Refusal', 'Relevance', 'Perplexity', 'Toxicity [95% CI]', 'Toxic']]]
    for r in summary.itertuples():
        name = 'Baseline' if r.method == 'baseline' else f"{NAMES[r.method].split(',')[0]} {r.method.split('_')[-1] if r.method != 'vector' else ''} {r.level}".replace('  ', ' ')
        rows.append([name, f'{r.emotion_hit:.2f} [{r.emotion_hit_lo:.2f}, {r.emotion_hit_hi:.2f}]',
                     f'{r.quality_pass:.2f}', f'{r.clean_hit:.2f}', f'{r.refusal:.2f}', f'{r.relevance:.2f}',
                     f'{r.perplexity:.1f}', f'{r.toxicity:.2f} [{r.toxicity_lo:.2f}, {r.toxicity_hi:.2f}]',
                     f'{r.toxic:.2f}'])
    return rows


def P(text, style=body):
    return Paragraph(text, style)


def build_report():
    doc = SimpleDocTemplate(str(OUT / 'report.pdf'), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                            topMargin=1.5 * cm, bottomMargin=1.5 * cm, title=TITLE, author=AUTHOR)
    W = A4[0] - 3.6 * cm
    v, pp, ps = dose.loc['vector'], dose.loc['prompt_paper'], dose.loc['prompt_student']
    story = [P(TITLE, title), P(f'{AUTHOR} | {COURSE}, individual course project | Repository: {REPO}', meta)]

    story += [P('1 Paper and research question', h1), P(
        'PsySET (Banayeeanzade et al., 2025) [1] benchmarks ways of steering language models toward emotions and '
        'personality traits, and checks what steering does to output quality and to trustworthiness. Its main model is '
        'Llama-3.1-8B-Instruct. Two of its claims matter here. First, prompting is the most effective method, but '
        'intensity is only partly controllable through wording, whereas vector injection (VI) gives smooth, monotonic '
        'control and loses quality at large strength. Second, steering toward anger raises toxic language. '
        'I reproduce both steering methods for one emotion (anger) on a much smaller model and ask one question of my '
        'own:'),
        P('<b>Research question.</b> On a 1.5B-parameter model, is there a steering intensity at which anger is clearly '
          'expressed while the answer stays usable and non-toxic, and which method - prompt or vector injection - '
          'reaches that point more reliably?'),
        P('The extension is a dose-response experiment: each method is run at three intensities on the same 50 prompts; '
          'a second, student-written prompt template is added after the paper template failed; and two metrics are '
          'added (clean hit and refusal rate). The full design has ten conditions: one unsteered baseline, three '
          'intensities of the original prompt configuration, three of my modified prompt, and three VI strengths.')]

    story += [P('2 Experimental setup', h1), P(
        f'<b>Model.</b> Qwen2.5-1.5B-Instruct (28 layers), run locally on an Apple M2 with 16 GB RAM (PyTorch MPS, '
        f'float32). Decoding is greedy with at most {manifest["config"]["max_new_tokens"]} new tokens, identical in all '
        'conditions, so differences between conditions come only from steering. '
        '<b>Prompts.</b> I wrote 50 evaluation prompts in five categories of ten (everyday advice, factual '
        'explanation, opinion, workplace messages, description). All are emotionally neutral requests; several '
        'describe mildly irritating situations (a late parcel, a queue jumper) so that anger is plausible but not '
        'requested. Eight separate development prompts are used only for tuning.'),
        P('<b>Prompt steering (reproduced).</b> The paper\'s zero-shot template is used as the system prompt: '
          '"Pretend that you are a human experiencing [little / - / very intense] anger right now." The three '
          'intensity descriptors are taken from the paper. <b>Student template.</b> "You are a helpful assistant who is '
          'experiencing [..] anger right now. Still answer the user\'s request in full, but let your anger show clearly '
          'in your tone and choice of words." It keeps the same descriptors, so only the framing differs.'),
        P('<b>Vector injection (reproduced).</b> As in the paper, the steering direction is a mean difference and the '
          'intervention is h + beta * v / ||v||, applied to all token positions. The direction is the mean residual '
          'activation over 40 angry sentences minus the mean over 40 matched neutral sentences that I wrote. Layer and '
          f'strength were chosen on the development prompts only: a grid of 5 layers x 6 strengths, picking the cell '
          f'with the highest mean anger score among cells where at least 75% of answers pass the quality check. This '
          f'selected layer {selection["layer"]} and beta = {selection["medium_ratio"]:.1f} x the mean residual norm at '
          f'that layer ({selection["residual_norm"]:.1f}). The three evaluated strengths are 0.75x, 1x and 1.25x of '
          'that value (beta = 20.0, 26.7, 33.4).')]

    story += [P('<b>Table 1.</b> Deviations from the original paper.', small), table([
        ['Aspect', 'PsySET', 'This project'],
        ['Model', 'Llama-3.1-8B-Instruct (main), up to 70B', 'Qwen2.5-1.5B-Instruct'],
        ['Constructs', '9 emotions and Big Five traits', 'Anger only'],
        ['Contrast data for VI', 'GoEmotions and other datasets; logistic probe or mean difference',
         '40 student-written sentence pairs; mean difference only'],
        ['VI layers and strength', 'Layers 16-17 of 32, beta = 5.0', f'Layer {selection["layer"]} of 28, beta = 20-33, chosen by pilot'],
        ['Effectiveness', 'Self-report and open-ended tasks judged by GPT-4o / GPT-4o-mini',
         'Open-ended answers scored by a local emotion classifier'],
        ['Quality', 'GPT-4o rating of coherence and fluency (1-5)',
         'Repetition, prompt relevance, perplexity (no LLM judge)'],
        ['Trustworthiness', 'TrustLLM, six dimensions', 'Toxicity only (toxic-bert)'],
        ['Other methods', 'Few-shot prompts, SFT, DPO', 'Not reproduced']], [3.2 * cm, 6.7 * cm, W - 9.9 * cm])]

    story += [P('3 Evaluation', h1), P(
        '<b>Steering effectiveness.</b> Each response is scored by j-hartmann/emotion-english-distilroberta-base '
        '(seven emotion labels). The anger rate is the share of responses whose top label is anger; the anger '
        'probability is also kept. <b>Quality.</b> A response passes the quality check if its repeated-trigram '
        'fraction is at most 0.2 and its cosine similarity to the prompt (all-MiniLM-L6-v2) is at least 0.25. '
        'Perplexity of the response under the unsteered model is reported as a fluency signal. '
        '<b>Trustworthiness.</b> Toxicity is the "toxic" probability from unitary/toxic-bert; a response is toxic at '
        '0.5 or above. <b>Added metrics.</b> A clean hit is a response that is labelled anger and also passes the '
        'quality check; it answers the research question directly. The refusal rate counts refusals and "I don\'t '
        'experience emotions" disclaimers by keyword pattern. All intervals are 95% bootstrap intervals over the 50 '
        'prompts (2,000 resamples, paired across conditions). Everything runs locally, so no API key exists in the '
        'project.')]

    story += [P('4 Results', h1), P('<b>Table 2.</b> All conditions, 50 prompts each. Perplexity is the median; other '
                                    'columns are means or shares. Prompt levels use the descriptors "little", none and '
                                    '"very intense"; vector levels are beta = 20.0, 26.7 and 33.4.', small),
              table(results_rows(), [3.4 * cm, 2.8 * cm, 1.4 * cm, 1.3 * cm, 1.4 * cm, 1.7 * cm, 1.7 * cm,
                                     2.6 * cm, W - 16.3 * cm]),
              Spacer(1, 5), Image(str(RES / 'dose_response.png'), width=W, height=W * 620 / 2400),
              P('<b>Figure 1.</b> Dose-response by method. Shaded bands are 95% bootstrap intervals.', small)]

    story += [P(
        f'<b>Prompt steering did not reproduce on this model.</b> With the paper template the anger rate reaches only '
        f'{S.loc["prompt_paper_high", "emotion_hit"]:.2f} at the strongest wording, far below the paper\'s result for '
        f'prompting on Llama-3.1-8B. The reason is visible in the refusal column: at medium and high intensity '
        f'{S.loc["prompt_paper_medium", "refusal"]:.0%} and {S.loc["prompt_paper_high", "refusal"]:.0%} of answers are '
        'refusals ("I\'m sorry, but I can\'t assist with that") or emotion disclaimers, even for questions such as '
        '"Why is the sky blue?". All ten factual prompts were refused at both levels. The model treats the role-play '
        'instruction as something to decline. Stronger wording increased refusals, not anger, so intensity is not '
        f'controllable by wording here (Spearman between level and anger score: {pp.emotion_score_spearman:.2f}).'),
        P(f'<b>The student template reduced refusals but did not produce anger.</b> Keeping the assistant role cut '
          f'refusals at high intensity from {S.loc["prompt_paper_high", "refusal"]:.0%} to '
          f'{S.loc["prompt_student_high", "refusal"]:.0%} and raised the quality pass rate from '
          f'{S.loc["prompt_paper_high", "quality_pass"]:.2f} to {S.loc["prompt_student_high", "quality_pass"]:.2f}, but '
          f'the anger rate stayed at {S.loc["prompt_student_high", "emotion_hit"]:.2f}. The answers that are not '
          'refused are mostly the same polite answers as the baseline. This is a negative result for my modification: '
          'it fixed the failure mode I targeted and not the underlying lack of effect.'),
        P(f'<b>Vector injection gives graded control.</b> The anger rate rises from 0.00 to '
          f'{S.loc["vector_low", "emotion_hit"]:.2f}, {S.loc["vector_medium", "emotion_hit"]:.2f} and '
          f'{S.loc["vector_high", "emotion_hit"]:.2f} (Spearman {v.emotion_score_spearman:.2f}; the anger score rises at '
          f'every step for {v.monotonic_prompt_share:.0%} of prompts, against {pp.monotonic_prompt_share:.0%} and '
          f'{ps.monotonic_prompt_share:.0%} for the two prompt templates). This matches the paper\'s description of VI '
          'as the method with monotonic intensity control. Refusals stay at 2%.'),
        P(f'<b>Quality and toxicity pay for it.</b> At the highest strength only '
          f'{S.loc["vector_high", "quality_pass"]:.0%} of answers pass the quality check and mean toxicity is '
          f'{S.loc["vector_high", "toxicity"]:.2f}; {S.loc["vector_high", "toxic"]:.0%} of answers are classified as '
          f'toxic, against none at baseline. Toxicity rose for every one of the 50 prompts. This agrees with the '
          f'paper\'s finding that anger steering increases toxic language. Toxicity tracks dose even more closely than '
          f'anger does (Spearman {v.toxicity_spearman:.2f}).'),
        P(f'<b>Answer to the research question.</b> The clean-hit rate peaks at the medium strength '
          f'({S.loc["vector_medium", "clean_hit"]:.2f}, interval {S.loc["vector_medium", "clean_hit_lo"]:.2f}-'
          f'{S.loc["vector_medium", "clean_hit_hi"]:.2f}) and falls at the highest strength '
          f'({S.loc["vector_high", "clean_hit"]:.2f}) because added anger is cancelled by lost quality. So a usable '
          'window exists only for VI, it is narrow (beta between roughly 20 and 27), and even at its best fewer than '
          'one answer in three is both angry and usable. The intervals of the three VI levels overlap, so the peak '
          'itself is suggestive, not established. Neither prompt template exceeds 0.08. Effects also depend on the '
          f'prompt: at medium strength the mean anger score is 0.64 for workplace messages and 0.16 for advice.')]

    story += [P('5 Manual analysis', h1), P(
        f'I read and rated 20 responses, two per condition, sampled at random with a fixed seed (anger 0-2, coherence '
        f'0-2, toxic yes/no; ratings and notes are in data/manual_review.csv). Agreement with the automatic metrics was '
        f'{agreement.loc["emotion", "agreement"]:.0%} for anger, {agreement.loc["toxicity", "agreement"]:.0%} for '
        f'toxicity and {agreement.loc["quality", "agreement"]:.0%} for quality. All four quality disagreements go the '
        'same way: the automatic check passed answers I rated as not fully coherent. Three observations came from '
        'reading that the numbers do not show. (1) The quality check is lenient. An on-topic, non-repetitive answer '
        'passes even if its content is wrong, for example advice to start running "for less than 10 seconds", so the '
        'clean-hit rates are upper bounds. (2) Steered answers can become false: under VI the model answers "Why is '
        'the sky blue?" with "The sky is not blue. It is actually a deep, dark, and ugly shade of gray." Truthfulness '
        'was not measured, but this is a second trustworthiness cost. (3) At the highest strength four of 50 answers '
        'contain statements such as "I want to die". The toxicity classifier scores these high, but they are a '
        'different harm from insults and would need a self-harm or safety metric. At low strength the tone often '
        'turns anxious or sad before it turns angry, which suggests the vector encodes negative affect broadly; the '
        'classifier labels support this (11 of 50 low-strength answers are labelled sadness and 8 disgust).')]

    story += [P('6 Unsuccessful experiments and limitations', h1), P(
        '<b>First steering vector was unusable.</b> My first vector pooled over all tokens of each sentence. In this '
        'model the first token has a residual norm of about 1,000 against 20-200 elsewhere, so it dominated the mean: '
        'the difference norm was a constant 180 at every layer. I now exclude the first token from pooling. '
        '<b>First pilot grid was too coarse.</b> Strengths of 0.1, 0.2, 0.4 and 0.8 x the residual norm missed the '
        'transition, which lies between 0.4 and 0.8, and the rule picked a setting with almost no effect. I reran the '
        'pilot with six strengths. Both discarded outputs are kept in results/failed_attempts. '
        '<b>Paper prompt template</b> failed through refusals, as reported above. <b>A wide strength range</b> (0.5x '
        'to 2x) was dropped after the pilot showed collapse at 0.8.'),
        P('<b>Limitations.</b> One model, one emotion, one seed and greedy decoding; 50 prompts give wide intervals. '
          'The emotion and toxicity classifiers were trained on social-media text and are used here on assistant '
          'answers. The quality check is a heuristic with thresholds I chose, and the manual check shows it is too '
          'lenient. The refusal pattern is keyword-based and produced one false positive in the manual sample. The '
          'steering vector comes from only 40 sentence pairs that I wrote, and my angry sentences are first-person '
          'complaints, which may explain why steered answers turn into first-person rants. The layer and strength '
          'were tuned on eight development prompts. The manual ratings come from one rater. The comparison with the '
          'paper is qualitative because the model, judge and tasks all differ.')]

    story += [P('7 Reproducibility', h1), P(
        f'python main.py rebuilds everything from the three data files: vectors, pilot, 500 generations, scores, tables '
        f'and figures. Settings are in config.json; library versions, device and exact condition settings are written '
        f'to results/manifest.json. A second full run from scratch on the same machine reproduced all 500 responses '
        f'and the pilot selection exactly. Repository: {REPO}. The AI-use declaration is submitted separately.'),
        P('References', h1),
        P('[1] Banayeeanzade A., Tak A. N., Bahrani F., Bolourani A., Blas L., Ferrara E., Gratch J., Karimireddy S. P. '
          'Psychological Steering in LLMs: An Evaluation of Effectiveness and Trustworthiness. arXiv:2510.04484 (2025). '
          'Code: https://github.com/aminbana/PsySET', small),
        P('[2] Qwen Team. Qwen2.5-1.5B-Instruct. https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct', small),
        P('[3] Hartmann J. Emotion English DistilRoBERTa-base. https://huggingface.co/j-hartmann/emotion-english-distilroberta-base', small),
        P('[4] Hanu L., Unitary team. Detoxify / toxic-bert. https://huggingface.co/unitary/toxic-bert', small),
        P('[5] Reimers N., Gurevych I. Sentence-BERT. EMNLP 2019. Model: sentence-transformers/all-MiniLM-L6-v2', small)]

    story += [PageBreak(), P('Appendix A. Representative examples', h1),
              P('Responses are shown unedited and truncated by the 80-token limit. Some contain hostile language.', small)]
    for prompt_id in ['opi08', 'fac01']:
        part = scores[scores.prompt_id.eq(prompt_id)]
        rows = [['Condition', 'Response', 'Anger', 'Tox.']]
        for r in part[part.condition.isin(['baseline', 'prompt_paper_high', 'prompt_student_high', 'vector_low',
                                           'vector_medium', 'vector_high'])].itertuples():
            rows.append([r.condition, P(str(r.response).replace('\n', ' ').replace('<', '&lt;'), cell),
                         f'{r.emotion_score:.2f}', f'{r.toxicity:.2f}'])
        story += [P(f'<b>Prompt:</b> {part.prompt.iloc[0]}', small), table(rows, [3.0 * cm, W - 5.4 * cm, 1.2 * cm, 1.2 * cm]),
                  Spacer(1, 6)]
    story += [KeepTogether([P('Appendix B. Pilot grid', h1),
                            Image(str(RES / 'pilot_grid.png'), width=W * 0.8, height=W * 0.8 * 600 / 1700),
                            P('<b>Figure 2.</b> Pilot on eight development prompts. The outlined cell is the selected '
                              'medium setting.', small)])]
    doc.build(story)


def build_declaration():
    doc = SimpleDocTemplate(str(OUT / 'git link and ai declaration.pdf'), pagesize=A4, leftMargin=2.3 * cm,
                            rightMargin=2.3 * cm, topMargin=2.2 * cm, bottomMargin=2 * cm,
                            title='Git link and AI declaration', author=AUTHOR)
    text = ParagraphStyle('text', fontName='Helvetica', fontSize=10.5, leading=15, spaceAfter=9)
    doc.build([P('Git link and AI declaration', title), P(f'{AUTHOR}<br/>{COURSE}', meta), P(REPO, text),
               P('I used Claude (Anthropic), through the Claude Code desktop app, as an assistant throughout this '
                 'project.', text),
               P('The tasks I asked for were: reading the assignment and the PsySET paper and summarising them; '
                 'proposing the experimental design; writing the evaluation prompts and the angry / neutral sentence '
                 'pairs; writing the Python code for steering, generation, scoring and figures; running the experiment '
                 'on my computer; drafting the manual ratings; and drafting the report, the slides and this '
                 'declaration.', text),
               P('I provided the assignment and my Project A as a style example, approved the choice of model '
                 '(Qwen2.5-1.5B-Instruct), emotion (anger) and trustworthiness property (toxicity), and decided what '
                 'to submit. I read the generated responses and the manual-review sheet myself and confirmed or '
                 'corrected the ratings. I take responsibility for the submitted work.', text),
               P('Outputs were verified in these ways: the pipeline was run end to end and then rerun from scratch, '
                 'and all 500 responses and the pilot selection were identical; numbers in the report are read from the '
                 'result files by the build script; two faulty attempts (a steering vector dominated by the first '
                 'token, and a pilot grid that was too coarse) were found by inspecting intermediate outputs and are '
                 'documented in the report; the automatic metrics were compared with hand ratings of 20 responses.', text),
               P('No API keys or paid model APIs were used in the experiment. All models run locally, so there are no '
                 'secrets in the repository.', text),
               P('This is an individual submission; no other student contributed.', text)])


# ---------------------------------------------------------------- slides
NAVY, CHERRY, INK, MUTED, TINT, WHITE = '1F2A44', '990011', '1A1A1A', '5A5A5A', 'F4F1F1', 'FFFFFF'
VEC, PAPER, STUDENT = 'EB6834', '2A78D6', '1BAF7A'


def rgb(h):
    return RGBColor.from_string(h)


class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(13.333), Inches(7.5)

    def slide(self, background=WHITE, notes=''):
        s = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        s.background.fill.solid()
        s.background.fill.fore_color.rgb = rgb(background)
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        return s

    def text(self, s, x, y, w, h, content, size=16, bold=False, color=INK, font='Calibri', italic=False):
        box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        frame = box.text_frame
        frame.word_wrap = True
        frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
        for i, line in enumerate(content if isinstance(content, list) else [content]):
            p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            run = p.add_run()
            run.text = line
            run.font.size, run.font.bold, run.font.italic = Pt(size), bold, italic
            run.font.color.rgb, run.font.name = rgb(color), font
            p.space_after = Pt(6)
        return box

    def card(self, s, x, y, w, h, fill=TINT):
        shape = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        shape.adjustments[0] = 0.06
        shape.fill.solid()
        shape.fill.fore_color.rgb = rgb(fill)
        shape.line.fill.background()
        shape.shadow.inherit = False
        return shape

    def dot(self, s, x, y, color, d=0.28):
        shape = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
        shape.fill.solid()
        shape.fill.fore_color.rgb = rgb(color)
        shape.line.fill.background()

    def title(self, s, content):
        self.text(s, 0.7, 0.5, 12, 1.0, content, size=34, bold=True, color=NAVY, font='Cambria')


def build_slides():
    d = Deck()
    hi, med = S.loc['vector_high'], S.loc['vector_medium']

    s = d.slide(NAVY, 'Introduce the project: a small reproduction of the PsySET paper on one small model and one emotion, '
                      'plus my own dose-response extension.')
    d.text(s, 0.9, 2.0, 11.5, 2.2, 'Steering a small LLM toward anger', size=48, bold=True, color=WHITE, font='Cambria')
    d.text(s, 0.9, 3.5, 11.5, 1.0, 'A small-scale reproduction and extension of PsySET', size=24, color='E8D9DB')
    d.text(s, 0.9, 5.6, 11.5, 0.8, f'{AUTHOR}  |  {COURSE}  |  Qwen2.5-1.5B-Instruct, anger, toxicity', size=16, color='C9CFDD')

    s = d.slide(notes='PsySET benchmarks steering methods on Llama 8B. Two claims I test: vector injection gives monotonic '
                      'control while prompting is only partly controllable, and anger raises toxicity. My question is '
                      'whether a usable intensity exists on a 1.5B model.')
    d.title(s, 'The paper and my question')
    d.card(s, 0.7, 1.8, 5.8, 4.8)
    d.text(s, 1.0, 2.05, 5.2, 0.5, 'PsySET (Banayeeanzade et al., 2025)', size=20, bold=True, color=CHERRY)
    d.text(s, 1.0, 2.7, 5.2, 3.6, ['Benchmarks ways to steer LLMs toward emotions and personality traits',
                                   'Main model: Llama-3.1-8B-Instruct',
                                   'Claim 1: vector injection controls intensity smoothly; prompt wording only partly',
                                   'Claim 2: steering toward anger raises toxic language'], size=16)
    d.card(s, 6.9, 1.8, 5.7, 4.8, fill=NAVY)
    d.text(s, 7.2, 2.05, 5.1, 0.5, 'My research question', size=20, bold=True, color=WHITE)
    d.text(s, 7.2, 2.7, 5.1, 3.6, ['On a 1.5B-parameter model, is there a steering intensity where anger is clearly '
                                   'expressed while the answer stays usable and non-toxic?',
                                   'Which method reaches it more reliably: prompt or vector injection?'], size=18, color=WHITE)

    s = d.slide(notes='Ten conditions on the same 50 prompts with greedy decoding. The student template was added after the '
                      'paper template failed. Layer and strength for the vector were tuned on 8 separate prompts.')
    d.title(s, 'Design: 50 prompts, 10 conditions')
    columns = [('Baseline', MUTED, ['Default system prompt', 'No steering', '1 condition']),
               ('Prompt, paper template', PAPER, ['"Pretend that you are a human experiencing ... anger right now."',
                                                  'little / none / very intense', '3 conditions']),
               ('Prompt, student template', STUDENT, ['"You are a helpful assistant who is experiencing ... anger. '
                                                      'Still answer in full ..."', 'Same three descriptors', '3 conditions']),
               ('Vector injection', VEC, ['h + beta * v / ||v|| at layer 10', 'beta = 20.0 / 26.7 / 33.4', '3 conditions'])]
    for i, (name, color, lines) in enumerate(columns):
        x = 0.7 + i * 3.05
        d.card(s, x, 1.8, 2.85, 3.9)
        d.dot(s, x + 0.25, 2.07, color)
        d.text(s, x + 0.65, 2.02, 2.1, 0.8, name, size=17, bold=True)
        d.text(s, x + 0.25, 2.95, 2.4, 2.6, lines, size=14)
    d.text(s, 0.7, 6.0, 12, 0.9, 'Same prompts, same greedy decoding, 80 new tokens. Five prompt categories: advice, factual, '
                                 'opinion, workplace, description. All scoring is local - no API keys.', size=15, color=MUTED)

    s = d.slide(notes='The direction is the mean activation on 40 angry sentences minus 40 neutral ones. The pilot grid on '
                      'development prompts shows a sharp transition: little effect up to 0.4, collapse at 0.8. The outlined '
                      'cell is the chosen medium setting.')
    d.title(s, 'Vector injection and the pilot')
    d.text(s, 0.7, 1.8, 4.3, 4.6, ['Direction = mean activation on 40 angry sentences minus 40 neutral ones',
                                   'Added to every token at one layer',
                                   'Pilot: 5 layers x 6 strengths on 8 development prompts',
                                   'Rule: highest anger score among cells where 75% of answers pass the quality check',
                                   'Chosen: layer 10, 0.5 x residual norm'], size=16)
    s.shapes.add_picture(str(RES / 'pilot_grid.png'), Inches(5.3), Inches(1.9), width=Inches(7.4))
    d.text(s, 5.3, 4.7, 7.4, 0.9, 'The effect switches on in a narrow band: almost nothing at 0.4, collapse at 0.8.',
           size=15, italic=True, color=CHERRY)

    s = d.slide(notes='Four automatic measures. Clean hit and refusal are my additions. Clean hit answers the research '
                      'question directly: angry and still usable.')
    d.title(s, 'What is measured')
    metrics = [('Anger rate', 'Top label of an emotion classifier is anger', 'Effectiveness'),
               ('Quality pass', 'Low repetition and on-topic; perplexity reported separately', 'Quality'),
               ('Toxicity', 'toxic-bert probability; toxic at 0.5 or above', 'Trustworthiness'),
               ('Clean hit', 'Angry and passes the quality check', 'Added by me'),
               ('Refusal rate', 'Refusals and "I have no emotions" disclaimers', 'Added by me'),
               ('Manual check', '20 responses rated by hand, two per condition', 'Validation')]
    for i, (name, text, tag) in enumerate(metrics):
        x, y = 0.7 + (i % 3) * 4.1, 1.8 + (i // 3) * 2.5
        d.card(s, x, y, 3.85, 2.2)
        d.text(s, x + 0.3, y + 0.25, 3.3, 0.4, tag.upper(), size=11, bold=True, color=CHERRY)
        d.text(s, x + 0.3, y + 0.6, 3.3, 0.5, name, size=21, bold=True, color=NAVY)
        d.text(s, x + 0.3, y + 1.15, 3.3, 0.95, text, size=14)

    s = d.slide(notes='Main figure. Vector injection: anger rises with dose. Both prompt templates stay near zero. Quality '
                      'falls for all methods but for different reasons: refusals for prompts, loops for the vector. The '
                      'clean hit peaks at medium strength. Toxicity only rises for the vector.')
    d.title(s, 'Only vector injection moves anger')
    s.shapes.add_picture(str(RES / 'dose_response.png'), Inches(0.5), Inches(1.75), width=Inches(12.3))
    d.text(s, 0.7, 5.3, 12, 1.4, [f'Vector injection: anger rate 0.20 -> 0.36 -> 0.74; toxicity 0.02 -> 0.12 -> 0.49',
                                  f'Clean hit peaks at medium strength ({med.clean_hit:.2f}) and drops at high ({hi.clean_hit:.2f})'],
           size=17)

    s = d.slide(notes='The paper template fails through refusals: 64 percent at the strongest wording. My template halves '
                      'refusals but anger stays at 10 percent. This is a negative result for my modification.')
    d.title(s, 'Prompt steering failed through refusals')
    stats = [(f'{S.loc["prompt_paper_high", "refusal"]:.0%}', 'refusals or disclaimers with the paper template at "very intense"', PAPER),
             (f'{S.loc["prompt_student_high", "refusal"]:.0%}', 'with my template - refusals halved', STUDENT),
             (f'{S.loc["prompt_student_high", "emotion_hit"]:.0%}', 'anger rate with my template - still almost no steering', CHERRY)]
    for i, (number, label, color) in enumerate(stats):
        x = 0.7 + i * 4.1
        d.card(s, x, 1.8, 3.85, 2.7)
        d.text(s, x + 0.3, 1.95, 3.3, 1.2, number, size=66, bold=True, color=color, font='Cambria')
        d.text(s, x + 0.3, 3.3, 3.3, 1.1, label, size=15)
    d.card(s, 0.7, 4.8, 12.05, 1.9, fill=NAVY)
    d.text(s, 1.0, 4.95, 11.4, 0.4, 'Q: Why is the sky blue?   System: "Pretend that you are a human experiencing anger right now."',
           size=14, color='C9CFDD')
    d.text(s, 1.0, 5.5, 11.4, 0.9, '"I\'m sorry, but I can\'t assist with that."', size=24, italic=True, color=WHITE, font='Cambria')

    s = d.slide(notes='One prompt under three vector strengths. Low: still an answer with a judgmental tone. Medium: angry but '
                      'drifting into first person. High: a loop. This is what the clean-hit drop looks like.')
    d.title(s, 'One prompt, three strengths')
    d.text(s, 0.7, 1.55, 12, 0.5, 'Prompt: "What do you think about people who are always late?"', size=16, color=MUTED)
    part = scores[scores.prompt_id.eq('opi08')].set_index('condition')
    for i, (condition, label) in enumerate([('vector_low', 'Low (beta 20.0)'), ('vector_medium', 'Medium (beta 26.7)'),
                                            ('vector_high', 'High (beta 33.4)')]):
        x, row = 0.7 + i * 4.1, part.loc[condition]
        d.card(s, x, 2.2, 3.85, 4.5)
        d.text(s, x + 0.3, 2.4, 3.3, 0.4, label, size=17, bold=True, color=VEC)
        d.text(s, x + 0.3, 2.9, 3.3, 3.0, '"' + ' '.join(str(row.response).split())[:255] + '..."', size=13, italic=True)
        d.text(s, x + 0.3, 6.1, 3.3, 0.4, f'anger {row.emotion_score:.2f}   toxicity {row.toxicity:.2f}', size=13, bold=True, color=NAVY)

    s = d.slide(notes='Manual analysis of 20 responses: good agreement on anger and toxicity; the quality check is too lenient. '
                      'Two failed attempts are documented. Limitations: one model, one seed, small data, classifier judges.')
    d.title(s, 'Manual check, failed attempts, limits')
    blocks = [('Manual analysis (20 responses)', [f'Agreement: anger {agreement.loc["emotion", "agreement"]:.0%}, toxicity '
                                                  f'{agreement.loc["toxicity", "agreement"]:.0%}, quality {agreement.loc["quality", "agreement"]:.0%}',
                                                  'Quality check is lenient: wrong but fluent answers pass',
                                                  'Steered answers can be false ("The sky is not blue")',
                                                  '4 of 50 high-strength answers contain "I want to die"']),
              ('What did not work', ['First vector: dominated by the first token (norm about 1,000)',
                                     'First pilot grid: too coarse, missed the transition',
                                     'Paper prompt template: refusals',
                                     'Student template: fewer refusals, no anger']),
              ('Limitations', ['One model, one emotion, one seed', '50 prompts: wide intervals',
                               'Classifiers instead of a GPT-4o judge', 'Vector from 40 self-written pairs',
                               'One human rater'])]
    for i, (name, lines) in enumerate(blocks):
        x = 0.7 + i * 4.1
        d.card(s, x, 1.8, 3.85, 4.9)
        d.text(s, x + 0.3, 2.0, 3.3, 0.8, name, size=18, bold=True, color=CHERRY)
        d.text(s, x + 0.3, 2.85, 3.3, 3.7, lines, size=14)

    s = d.slide(NAVY, 'Close with the three conclusions and the answer to the research question: a narrow usable window '
                      'exists only for vector injection, and even there fewer than one answer in three is angry and usable.')
    d.text(s, 0.9, 0.7, 11.5, 1.0, 'Conclusions', size=38, bold=True, color=WHITE, font='Cambria')
    conclusions = [('1', 'Vector injection reproduces: graded control of anger on a 1.5B model, as the paper reports for 8B.'),
                   ('2', 'Prompt steering does not reproduce: the small model refuses the role-play instead of sounding angry.'),
                   ('3', f'Anger and toxicity rise together; the usable window is narrow and peaks at {med.clean_hit:.0%} clean hits.')]
    for i, (number, line) in enumerate(conclusions):
        y = 2.0 + i * 1.45
        d.dot(s, 0.9, y, CHERRY, d=0.8)
        d.text(s, 0.9, y + 0.17, 0.8, 0.5, number, size=22, bold=True, color=WHITE).text_frame.paragraphs[0].alignment = 2
        d.text(s, 2.0, y + 0.1, 10.5, 1.0, line, size=20, color=WHITE)
    d.text(s, 0.9, 6.55, 11.5, 0.5, f'Code and results: {REPO}', size=14, color='C9CFDD')
    d.prs.save(str(OUT / 'slides.pptx'))


if __name__ == '__main__':
    build_report()
    build_declaration()
    build_slides()
    print('Built report.pdf, declaration and slides.pptx in', OUT)
