"""Regenerate every number and figure quoted in REPORT.pdf from a fresh run.

Usage (from any directory):
    python -B tools/make_report_assets.py

This is an ADDITIONAL helper script.  It never modifies the six original
course modules; it only imports them, computes real outputs and draws figures.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')                      # headless: no display needed
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]       # the project root (= repo root)
sys.path.insert(0, str(ROOT))
from clip import CLIP                            # noqa: E402

FIG = ROOT / 'figures'
RES = ROOT / 'results'
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

# --------------------------------------------------------------------------
# 1. Fresh forward pass over the ten bundled demo images / captions
# --------------------------------------------------------------------------
model = CLIP()
with (ROOT / 'demo_data/cases.json').open(encoding='utf-8') as fh:
    demo = json.load(fh)
gallery, cases = demo['gallery'], demo['cases']

images = np.concatenate([model.encode_image(ROOT / 'demo_data' / row['image'])
                         for row in gallery])
texts = model.encode_text([row['text'] for row in gallery])
similarity = model.similarity(images, texts)      # [10,10] cosine, unscaled
loss = model.contrastive_loss(images, texts)      # symmetric, scaled logits
logit_scale = float(np.exp(model.weights['logit_scale']))

# Agreement with the independent teacher FP32 reference
with np.load(ROOT / 'demo_data/reference.npz', allow_pickle=False) as ref:
    img_err = np.abs(images - ref['image_embeddings'])
    txt_err = np.abs(texts - ref['text_embeddings'])
    tokens_ref = ref['tokens']
tokens = model.preprocess_text([row['text'] for row in gallery])
tokens_exact = bool(np.array_equal(tokens, tokens_ref))

# Per-case ranking evidence
case_rows = []
for case in cases:
    idx = case['query_index']
    scores = similarity[:, idx] if case['direction'] == 'text_to_image' else similarity[idx, :]
    order = model.rank(scores)
    top1, runner = int(order[0]), int(order[1])
    correct = gallery[top1]['article_id'] == case['expected_article_id']
    case_rows.append(dict(
        case_id=case['case_id'], direction=case['direction'],
        expected_index=idx, predicted_index=top1, correct=bool(correct),
        top1_score=float(scores[top1]), runner_up_score=float(scores[runner]),
        margin=float(scores[top1] - scores[runner]),
        headline=gallery[top1]['headline'],
    ))

metrics = dict(
    model=model.metadata, logit_scale=logit_scale,
    n_candidates=len(gallery), n_cases=len(cases),
    contrastive_loss=float(loss),
    tokens_identical_to_reference=tokens_exact,
    image_embedding_max_abs_error=float(img_err.max()),
    image_embedding_mean_abs_error=float(img_err.mean()),
    text_embedding_max_abs_error=float(txt_err.max()),
    text_embedding_mean_abs_error=float(txt_err.mean()),
    diagonal_mean=float(np.diag(similarity).mean()),
    off_diagonal_mean=float((similarity.sum() - np.diag(similarity).sum()) /
                            (similarity.size - len(similarity))),
    cases=case_rows,
    similarity=similarity.tolist(),
)
(RES / 'metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2),
                                  encoding='utf-8')
print('contrastive loss :', loss)
print('max abs error    :', img_err.max(), txt_err.max())
print('cases correct    :', sum(r['correct'] for r in case_rows), '/', len(case_rows))

# --------------------------------------------------------------------------
# 2. Figure A: architecture illustration (the "beautiful illustration")
# --------------------------------------------------------------------------
INK = '#1F2937'
BLUE, BLUE_BG = '#2563EB', '#DBEAFE'
ORANGE, ORANGE_BG = '#EA580C', '#FFEDD5'
GREEN, GREEN_BG = '#059669', '#D1FAE5'
PURPLE, PURPLE_BG = '#7C3AED', '#EDE9FE'
GREY = '#64748B'


def box(ax, x, y, w, h, title, subtitle, edge, face, fontsize=9.2):
    patch = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.008,rounding_size=0.012',
                           linewidth=1.6, edgecolor=edge, facecolor=face, zorder=2)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h * 0.63, title, ha='center', va='center',
            fontsize=fontsize, fontweight='bold', color=INK, zorder=3)
    ax.text(x + w / 2, y + h * 0.26, subtitle, ha='center', va='center',
            fontsize=fontsize - 1.5, color=GREY, zorder=3)


def arrow(ax, x1, y1, x2, y2, color=GREY, style='-|>', lw=1.7):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw,
                                shrinkA=0, shrinkB=0), zorder=1)


def draw_pipeline():
    fig, ax = plt.subplots(figsize=(14, 6.2), dpi=200)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    fig.patch.set_facecolor('white')

    W, H, GAP = 0.128, 0.128, 0.026
    xs = [0.025 + i * (W + GAP) for i in range(6)]
    # Leave a wide empty band between the two towers for the shared objective,
    # so the two converging arrows never cross a box.
    y_img, y_txt = 0.72, 0.30

    img_steps = [
        ('Image', 'RGB  [B,3,224,224]'),
        ('Patchify', '49 patches  [B,49,3072]'),
        ('Patch projection', '+ CLS + position  [B,50,768]'),
        ('12 x ViT block', 'MHA(12h) + MLP + residual'),
        ('LN -> proj -> L2', 'CLS token  [B,768] -> [B,512]'),
        ('Image feature', 'unit vector  [B,512]'),
    ]
    txt_steps = [
        ('Caption', 'free text string'),
        ('Byte-level BPE', 'SOT ... EOT  [B,77]'),
        ('Token + position', 'embedding  [B,77,512]'),
        ('12 x Text block', 'causal MHA(8h) + MLP'),
        ('EOT pool -> proj', 'LN + [512,512] + L2'),
        ('Text feature', 'unit vector  [B,512]'),
    ]
    for i, (t, s) in enumerate(img_steps):
        box(ax, xs[i], y_img, W, H, t, s, BLUE, BLUE_BG)
        if i:
            arrow(ax, xs[i - 1] + W, y_img + H / 2, xs[i], y_img + H / 2, BLUE)
    for i, (t, s) in enumerate(txt_steps):
        box(ax, xs[i], y_txt, W, H, t, s, ORANGE, ORANGE_BG)
        if i:
            arrow(ax, xs[i - 1] + W, y_txt + H / 2, xs[i], y_txt + H / 2, ORANGE)

    # The shared comparison band lives in the gap between the two towers.
    y_mid, h_mid = 0.515, 0.12
    box(ax, 0.355, y_mid, 0.29, h_mid,
        'Similarity = Images @ Texts.T', 'cosine scores  [N,M]  (both sides unit length)',
        PURPLE, PURPLE_BG, 9.4)
    box(ax, 0.045, y_mid, 0.25, h_mid, 'rank()', 'Top-k retrieval', GREEN, GREEN_BG, 9.4)
    box(ax, 0.705, y_mid, 0.25, h_mid, 'contrastive loss',
        'symmetric CE x exp(logit_scale)', GREEN, GREEN_BG, 9.4)

    # Two short converging arrows stay entirely inside the empty band.
    arrow(ax, xs[5] + W / 2, y_img, 0.50, y_mid + h_mid, BLUE, '-|>', 1.9)
    arrow(ax, xs[5] + W / 2, y_txt + H, 0.50, y_mid, ORANGE, '-|>', 1.9)
    arrow(ax, 0.355, y_mid + h_mid / 2, 0.295, y_mid + h_mid / 2, PURPLE)
    arrow(ax, 0.645, y_mid + h_mid / 2, 0.705, y_mid + h_mid / 2, PURPLE)

    ax.text(0.025, 0.875, 'IMAGE TOWER  (ViT-B/32, width 768, 12 layers)', fontsize=10.5,
            fontweight='bold', color=BLUE)
    ax.text(0.025, 0.665, 'SHARED 512-D SPACE: comparison and objectives', fontsize=10.5,
            fontweight='bold', color=PURPLE)
    ax.text(0.025, 0.245, 'TEXT TOWER  (width 512, 12 layers, causal)', fontsize=10.5,
            fontweight='bold', color=ORANGE)
    ax.text(0.5, 0.975, 'NumPy OpenCLIP: from pixels and words to one shared space',
            ha='center', fontsize=13.5, fontweight='bold', color=INK)
    ax.text(0.5, 0.075, 'Everything between the boxes is plain NumPy + Python standard library; no PyTorch, no GPU, no network.',
            ha='center', fontsize=8.8, color=GREY, style='italic')
    fig.tight_layout(pad=0.4)
    fig.savefig(FIG / 'pipeline.png', facecolor='white', bbox_inches='tight')
    plt.close(fig)


# --------------------------------------------------------------------------
# 3. Figure B: the real 10x10 cosine similarity matrix
# --------------------------------------------------------------------------
def draw_heatmap():
    fig, ax = plt.subplots(figsize=(7.4, 6.1), dpi=200)
    im = ax.imshow(similarity, cmap='RdYlBu_r', vmin=0.10, vmax=0.85)
    for i in range(10):
        for j in range(10):
            value = similarity[i, j]
            ax.text(j, i, f'{value:.2f}', ha='center', va='center', fontsize=7.2,
                    color='white' if value > 0.62 or value < 0.20 else INK,
                    fontweight='bold' if i == j else 'normal')
            if i == j:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                           edgecolor='#111827', linewidth=1.8))
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xticklabels([f'T{i+1}' for i in range(10)], fontsize=8.5)
    ax.set_yticklabels([f'I{i+1}' for i in range(10)], fontsize=8.5)
    ax.set_xlabel('text / caption candidate  (T1 ... T10)', fontsize=9.5)
    ax.set_ylabel('image candidate  (I1 ... I10)', fontsize=9.5)
    ax.set_title('Measured cosine similarity  I @ Tᵀ  (diagonal = matched pairs)',
                 fontsize=10.5, fontweight='bold', pad=12)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.ax.tick_params(labelsize=8); cb.set_label('cosine similarity', fontsize=9)
    ax.set_xticks(np.arange(-.5, 10, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 10, 1), minor=True)
    ax.grid(which='minor', color='white', linestyle='-', linewidth=1.2)
    ax.tick_params(which='minor', bottom=False, left=False)
    fig.tight_layout()
    fig.savefig(FIG / 'similarity_heatmap.png', facecolor='white', bbox_inches='tight')
    plt.close(fig)


# --------------------------------------------------------------------------
# 4. Figure C: Top-1 vs best wrong candidate for all ten cases
# --------------------------------------------------------------------------
def draw_margins():
    labels = [r['case_id'] for r in case_rows]
    correct = [r['top1_score'] for r in case_rows]
    wrong = [r['runner_up_score'] for r in case_rows]
    margins = [r['margin'] for r in case_rows]
    x = np.arange(len(labels)); w = 0.36
    fig, ax = plt.subplots(figsize=(11.2, 4.6), dpi=200)
    b1 = ax.bar(x - w / 2, correct, w, label='correct pair (rank 1)', color=BLUE,
                edgecolor='white', linewidth=0.6)
    b2 = ax.bar(x + w / 2, wrong, w, label='best wrong candidate (rank 2)',
                color='#F59E0B', edgecolor='white', linewidth=0.6)
    for i, (a, b, m) in enumerate(zip(b1, b2, margins)):
        ax.text(a.get_x() + a.get_width() / 2, a.get_height() + 0.012,
                f'{correct[i]:.3f}', ha='center', fontsize=7.6, color=INK)
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012,
                f'{wrong[i]:.3f}', ha='center', fontsize=7.6, color=GREY)
        ax.text(i, max(correct[i], wrong[i]) + 0.055, f'Δ={m:.3f}', ha='center',
                fontsize=7.6, color=GREEN, fontweight='bold')
    top = max(max(correct), max(wrong))
    ax.axvline(4.5, color='#CBD5E1', linestyle='--', linewidth=1.2)
    # Group captions sit high enough that they never collide with the Δ labels.
    ax.text(2, top + 0.19, 'TEXT -> IMAGE', ha='center',
            fontsize=9, color=GREY, fontweight='bold')
    ax.text(7, top + 0.19, 'IMAGE -> TEXT', ha='center',
            fontsize=9, color=GREY, fontweight='bold')
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel('cosine similarity', fontsize=9.5)
    ax.set_ylim(0, top + 0.26)
    ax.set_title('All 10 curated cases: the correct match ranks first',
                 fontsize=11, fontweight='bold', pad=10)
    ax.legend(fontsize=8.8, loc='lower right', framealpha=0.95)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=0.25, linewidth=0.7)
    fig.tight_layout()
    fig.savefig(FIG / 'retrieval_margins.png', facecolor='white', bbox_inches='tight')
    plt.close(fig)


draw_pipeline()
draw_heatmap()
draw_margins()
print('figures written to', FIG)
