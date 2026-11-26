# Figures for the report: dose-response small multiples and the pilot grid.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

SURFACE, INK, MUTED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
COLORS = {'prompt_paper': '#2a78d6', 'vector': '#eb6834', 'prompt_student': '#1baf7a'}
LABELS = {'prompt_paper': 'Prompt (paper template)', 'vector': 'Vector injection', 'prompt_student': 'Prompt (student template)'}
LEVELS = ['baseline', 'low', 'medium', 'high']
PANELS = [('emotion_hit', 'Responses classified as anger'), ('quality_pass', 'Responses passing quality check'),
          ('clean_hit', 'Angry and usable (clean hit)'), ('toxicity', 'Mean toxicity score')]


def style(ax, title):
    ax.set_title(title, fontsize=10, color=INK, loc='left')
    ax.set_facecolor(SURFACE)
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    for side in ['top', 'right', 'left']:
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(GRID)


def dose_response_figure(summary, path):
    """One panel per metric; x is steering intensity, one line per method, baseline shared at x = 0."""
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.1), facecolor=SURFACE)
    base = summary[summary.method.eq('baseline')].iloc[0]
    for ax, (metric, title) in zip(axes, PANELS):
        style(ax, title)
        ends = {}
        for method, color in COLORS.items():
            part = summary[summary.method.eq(method)].set_index('level').loc[LEVELS[1:]]
            y = [base[metric]] + part[metric].tolist()
            lo = [base[metric + '_lo']] + part[metric + '_lo'].tolist()
            hi = [base[metric + '_hi']] + part[metric + '_hi'].tolist()
            ax.fill_between(range(4), lo, hi, color=color, alpha=0.12, linewidth=0)
            ax.plot(range(4), y, color=color, linewidth=2, marker='o', markersize=5, label=LABELS[method])
            ends[method] = y[-1]
        # End-value labels, pushed apart so close series stay readable.
        position = -1.0
        for method, value in sorted(ends.items(), key=lambda item: item[1]):
            position = max(value, position + 0.07)
            ax.text(3.12, position, f'{value:.2f}', fontsize=8, color=INK, va='center')
            ax.plot([3.03, 3.1], [value, position], color=COLORS[method], linewidth=1)
        ax.set_xticks(range(4), LEVELS)
        ax.set_xlim(-0.2, 3.5)
        ax.set_ylim(0, 1.02)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK, loc='upper left')
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def pilot_figure(grid, selection, path):
    """Pilot grid: anger score and quality pass by layer and relative strength (single-hue sequential)."""
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3), facecolor=SURFACE)
    for ax, (metric, title) in zip(axes, [('emotion_score', 'Mean anger score (dev prompts)'),
                                          ('quality_pass', 'Share passing quality check')]):
        wide = grid.pivot(index='layer', columns='ratio', values=metric)
        ax.imshow(wide.values, cmap='Blues', vmin=0, vmax=1, aspect='auto')
        ax.set_title(title, fontsize=10, color=INK, loc='left')
        ax.set_xticks(range(wide.shape[1]), [f'{r:g}' for r in wide.columns])
        ax.set_yticks(range(wide.shape[0]), wide.index)
        ax.set_xlabel('Strength (x residual norm)', fontsize=8, color=MUTED)
        ax.set_ylabel('Layer', fontsize=8, color=MUTED)
        ax.tick_params(colors=MUTED, labelsize=8, length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        for i in range(wide.shape[0]):
            for j in range(wide.shape[1]):
                value = wide.values[i, j]
                ax.text(j, i, f'{value:.2f}', ha='center', va='center', fontsize=8,
                        color='white' if value > 0.55 else INK)
        row, col = list(wide.index).index(selection['layer']), list(wide.columns).index(selection['medium_ratio'])
        ax.add_patch(plt.Rectangle((col - 0.5, row - 0.5), 1, 1, fill=False, edgecolor=INK, linewidth=2))
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def make_figures(out):
    import json
    dose_response_figure(pd.read_csv(out / 'summary.csv'), out / 'dose_response.png')
    pilot_figure(pd.read_csv(out / 'pilot_summary.csv'), json.loads((out / 'pilot_selection.json').read_text()),
                 out / 'pilot_grid.png')
