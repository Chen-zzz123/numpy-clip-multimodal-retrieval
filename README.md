# NumPy OpenCLIP Multimodal Retrieval — Final Project (P4)

A from-scratch **NumPy-only FP32** implementation of the image tower, text tower,
similarity and symmetric contrastive loss of a fine-tuned **OpenCLIP ViT-B/32**.
All 45 blank steps (TODO-01 … TODO-09) in the course student package are filled in.
No PyTorch, no GPU, no network access at run time.

**Repository:** <https://github.com/Chen-zzz123/numpy-clip-multimodal-retrieval>
**Report:** [`REPORT.pdf`](REPORT.pdf) — source: [`REPORT.tex`](REPORT.tex), built on the SZU
experiment-report template ([ChaoFan996/Experiment-Report-Template-SZU](https://github.com/ChaoFan996/Experiment-Report-Template-SZU)) with **XeLaTeX**; upload `REPORT.tex` + `figures/` to Overleaf and set the compiler to XeLaTeX.
**Author:** Chen Sihan (陈思翰), Python Programming, Shenzhen University, 8 December 2026

---

## Headline results

```
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2921942248535493e-05
T2I-01 ... I2T-05 : 10 × PASS
Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.
```

| Check | Result |
| --- | --- |
| BPE tokens vs. independent reference | **byte-identical** |
| Image embedding max / mean abs. error | **4.13e-07 / 5.97e-08** (tolerance `rtol=5e-4, atol=5e-5`) |
| Text embedding max / mean abs. error | **2.76e-07 / 4.44e-08** |
| Symmetric contrastive loss | **1.2922e-05** (finite, ≥ 0) |
| Curated retrieval cases | **10 / 10** (5 text→image + 5 image→text) |
| Mean matched-pair / wrong-pair cosine | **0.782 / 0.548** |

Full transcript: [`results/check_log.txt`](results/check_log.txt). Machine-readable numbers:
[`results/metrics.json`](results/metrics.json).

## Compliance with the submission requirements

| Course requirement | Where it is satisfied |
| --- | --- |
| Report **less than 5 pages**, excluding covers | `REPORT.pdf` = cover 1 + **body 4** + grading page 1 (A4) |
| A **beautiful illustration** | `figures/pipeline.png` as Figure 1 (full-width data-flow diagram); plus two measured-result figures (10×10 cosine heat map, per-case margins) |
| **Highlight your code results** | Green highlighted result box in 4.1, the five-row verification table, a code listing, and Figure 3 |
| A **Readme file** to reproduce the results | this `README.md`, section 3 (five commands) |
| **Sufficient annotations and comments** | every one of the 45 filled steps carries a shape/dimension comment; `REPORT.tex` section 2 explains each decision |
| **GitHub link in the report** | section 4.3 of `REPORT.pdf` (and section 4.4 gives the four reproduction commands) |
| Suggestion: Write with Overleaf | `REPORT.tex` compiles on Overleaf with **XeLaTeX** (`fontspec` + `xeCJK`, Noto Serif CJK SC); `figures/` are self-contained PNGs |

---

## 1. What was changed

Only the three files containing the exercise blanks were edited. Every original
Step comment, every provided step, every parameter and every reference file is
kept exactly as issued; the `[TODO-0X]` markers are preserved so each of the nine
exercise groups is still visible.

| File | Groups | Blanks filled |
| --- | --- | ---: |
| `image_encoder.py` | TODO-01 … TODO-06 | 34 |
| `text_encoder.py` | TODO-07 | 4 |
| `clip.py` | TODO-08, TODO-09 | 7 |
| **Total** | **9 groups** | **45** |

Unchanged course files: `preprocess_image.py`, `preprocess_text.py`, `helpers.py`,
`test.py`, `requirements.txt`, `CHECKS.json`, `SOURCE-MANIFEST.json`, `data.csv`,
`demo_data/` and `openclip.npz`. See `STUDENT_HANDOUT_README.md` for the original
handout text. `tools/make_report_assets.py`, `figures/`, `results/`, `REPORT.*` are
**additions** that never modify the six original modules.

## 2. Environment

- Python 3.9+ (verified on **Python 3.13.14**, Windows)
- `numpy>=1.24` (verified **2.5.4**), `Pillow>=10` (verified **12.3.0**)
- Optional, only to redraw the report figures: `matplotlib` (verified **3.11.2**)
- Everything runs locally and offline. `test.py` looks for the model and demo data
  relative to its own file, so it can be launched from any working directory.

## 3. Reproduce in five commands

`openclip.npz` is **613 MB** and exceeds GitHub's 100 MB single-file limit, so it is
listed in `.gitignore` and is **not** in the repository. Copy it once from the course
package (step 3 below). Everything else in this directory is in the repo.

```bash
# 1) get the code
git clone https://github.com/Chen-zzz123/numpy-clip-multimodal-retrieval.git
cd numpy-clip-multimodal-retrieval

# 2) dependencies
python -m pip install -r requirements.txt

# 3) copy the course-provided weights next to test.py (one file, byte-identical),
#    from wherever you unpacked the course zip:
#    Windows:     copy "C:\path\to\project4-multimodal-student\openclip.npz" ".\openclip.npz"
#    macOS/Linux: cp /path/to/project4-multimodal-student/openclip.npz .

# 4) the graded numerical check
python -B test.py --check

# 5) try the retrieval app
python -B test.py --text "a person riding a bicycle"
python -B test.py --image demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg
python -B test.py --text "a basketball player" --output results
python -B test.py --interactive          # free text or an image path, 'q' to quit
```

Expected SHA-256 of `openclip.npz` (from `CHECKS.json`):
`462e438871d75a33e1d98ad7c02101d1e6b31476214167fc79747f4030a964bd`.

To regenerate **every number and figure** in the report from a fresh forward pass:

```bash
python -B tools/make_report_assets.py
```

## 4. Implementation notes (the nine exercise groups)

| Group | Core idea |
| --- | --- |
| TODO-01 | `224 = 7×32`; reshape to `[B,3,7,32,7,32]`, transpose `(0,2,4,1,3,5)`, flatten to `[B,49,3072]`. This order must match the flattened conv1 kernel. |
| TODO-02 | Reshape the last axis to `(H, 64)`, then move heads before tokens → `[B,H,L,64]`. |
| TODO-03 | Fused `x @ W.T + b` → split Q/K/V → `Q @ Kᵀ / √64` → causal mask (text) → stable softmax → `P @ V` → merge heads → output projection. |
| TODO-04 | Pre-LN block: `x + Attn(LN1(x), causal)`, then `x + MLP(LN2(x))` with GELU and a 4× expansion. |
| TODO-05 | `patches @ patch_weight.T` (no bias), prepend CLS, add learned positions → `[B,50,768]`. |
| TODO-06 | `LN_pre` → 12 blocks (`causal=False`) → CLS token → `LN_post` → `visual.proj` → L2 normalise → `[B,512]`. |
| TODO-07 | 12 blocks with `causal=True` → `ln_final` → pool the first EOT (`argmax`, since EOT = 49407 is the largest id) → `text_projection` → L2 → `[B,512]`. |
| TODO-08 | Both sides are unit vectors, so `images @ texts.T` is already the cosine matrix `[N,M]`. |
| TODO-09 | `logits = 100 · similarity` (`exp(logit_scale)=100`), then symmetric cross-entropy over `logits` and `logits.T` using log-sum-exp; average both directions. |

Two details that decide whether the FP32 reference is matched:

- **Weight orientation.** All PyTorch/OpenCLIP linear weights are `[out,in]`, so
  projections use `W.T`; but `visual.proj` and `text_projection` were exported as
  `[in,out]` and must **not** be transposed.
- **Numerical stability.** Softmax subtracts the row maximum before `exp`; the loss
  does the same and uses `math.log` on the summed exponentials. Keeping scalars as
  `np.float32` avoids an accidental float64 upcast in NumPy 2.x.

## 5. Files in this submission

```
REPORT.pdf / REPORT.tex        experiment report, SZU template (body 4 pages; XeLaTeX)
legacy/REPORT_EN.*             earlier English-styled edition, kept for comparison
README.md                      this file (reproduction guide)
STUDENT_HANDOUT_README.md      original course handout, kept for reference
figures/pipeline.png           architecture illustration
figures/similarity_heatmap.png measured 10×10 cosine matrix
figures/retrieval_margins.png  top-1 vs. best wrong candidate, all 10 cases
results/check_log.txt          verbatim `test.py --check` transcript
results/metrics.json           all reported numbers, from a fresh run
results/assets_log.txt         figure-generation transcript
tools/make_report_assets.py    regenerates the figures and metrics above
*.py                           completed model + provided preprocessing/test entry
demo_data/                     ten images, ten captions, cases and teacher FP32 reference
data.csv                       20,000 original source records (unchanged)
openclip.npz                   course weights (local only, git-ignored, 613 MB)
```

## 6. Scope of the evidence

The ten cases are **curated success examples** shipped with the course package;
`10/10` is a correctness check of the implementation against the teacher FP32
reference, **not** accuracy on the full 20,000-record dataset. The root `data.csv`
keeps the full original records for provenance, but the package does not ship all
20,000 images or their pre-computed features.
