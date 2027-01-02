# Next actions — from 0.35 to a competitive score

Companion docs:

- `docs/finetune-performance-report.md` — why our 0.32 sits beside public 0.68–0.78 notebooks.
- `docs/score-improvement-plan.md` — staged plan with expected scores and effort ranking.

This file is the working checklist. Tick an item only when its result is recorded in the experiment log.

---

## Current state (2026-12-30)

| Item | Value |
|---|---|
| Baseline submit | TF-IDF, OOF BA 0.3152 |
| Local fold-0 frozen probe | 0.3426 |
| Local fold-0 LoRA | 0.3519 (epoch 1; epoch 2 = 0.3407, early stop) |
| Local artifact on disk | none in this checkout (`outputs/finetune/qwen35-9b/` is empty) |
| Public scores | Version 1 TF-IDF **0.320** (keep selected). Version 3 **0.272** and Version 4 **0.279** ran the LoRA on the post-trained `Qwen3.5-9B` folder under fp16 autocast. |
| Host GPU here | 2 × Tesla V100-SXM2-16GB (not the RTX PRO 4500 Blackwell from the notebook log) |
| Base snapshot | `hf_cache/qwen3.5-9b-base` now points at `Model-download/Qwen3.5-9B-Base`. Until 2026-01-02 it pointed at the post-trained `Qwen3.5-9B`, so `local-fold0` (val_ba 0.3519) was not trained on Base. Do not serve that adapter on the real Base checkpoint. |
| Data | `dataset/name-that-llm/{train.csv,test.csv,sample_submission.parquet}` present |

Note: this host is pre-Ampere (V100). `auto_tune` selects `dtype=fp32`, no AMP, and model-parallel if 2 GPUs are used. Check the V100 CPU-staged device-copy workaround in `docs/finetune.md` if a 2-GPU run returns NaNs.

---

## Stage 0 — Verify the current artifact (do first)

- [ ] Produce or locate `local-fold0` (adapter + `head.pt`). On this host use the local notebook with `NTL_SMOKE=0`, `NTL_FOLDS=0`, `NTL_EPOCHS=2`, `NTL_OUT=outputs/finetune/qwen35-9b`.
- [ ] Reload in a fresh Hugging Face process (`NTL_UNSLOTH=0`, `NTL_RELOAD=1`). Record `RELOAD OK: max_abs_diff=...`.
- [ ] Predict fold-0 validation from the reloaded bundle and confirm `val_ba ≈ 0.3519`.
- [x] Confirm which path the scored submit notebook uses for Qwen. Version 4 used the LoRA + `head.pt` on the post-trained `Qwen3.5-9B` folder (public 0.279). Version 1 was the TF-IDF fallback (0.320).
- [ ] Save fold-0 predictions (id, gold, pred, 18 probabilities) as the reference file for all Stage 1 ablations.

**Gate:** reloaded artifact reproduces 0.3519 ± 0.003 and predictions are saved. If not, fix export/reload before modelling.

---

## Stage 1 — Make one 9B model actually learn

All runs: fold 0, same `GroupKFold(5)` on `prompt_id`, seed 42, log probe BA, epoch BAs, exported BA, per-class recall.

Code lives in the training notebooks only (never `src/name-that-llm-submit.ipynb`, never a Python package). Shared recipe means the same edit goes to `src/local/`, `src/colab/`, `src/runpod/`, `src/vastai/`, `src/kaggle/name-that-llm-prediction.ipynb` once an experiment is accepted. For quick ablations, a single scratch copy of the local notebook is enough; do not diverge the five shells until the gate passes.

### 1.1 Features

- [ ] Extract hidden states from the last N layers (start with last 4 layers, also try layer 24). Pool **last non-pad token** and **mean over passage tokens** (exclude instruction/suffix tokens where practical). Concatenate or train separate heads.
- [ ] Add **prompt-centred head**: on training rows subtract per-`prompt_id` mean feature; at inference subtract the validation/test prompt-group mean. Blend plain and centred logits (start 0.5/0.5, tune on fold 0).
- [ ] Replace fixed `feat_mean`/`feat_std` buffers with learnable `LayerNorm`/`RMSNorm` in the head, or recompute the scaler from the adapted backbone at checkpoint selection; never keep the frozen-probe scaler after LoRA updates.

### 1.2 Optimisation

- [ ] Raise learning rates: `lr_lora = 1e-4` (then try `3e-4`), `lr_head = 1e-3`.
- [ ] Train 3–6 epochs, eval each epoch, keep best checkpoint with patience 2 (relax the "must beat probe at epoch 1 or stop" rule).
- [ ] Try two-phase: freeze backbone, train head 1–2 epochs; then unfreeze LoRA at lower LR.
- [ ] Fix gradient accumulation loss normalisation: pass `num_items_in_batch` through `AuthorClassifier.forward` (or configure `model_accepts_loss_kwargs` correctly).
- [ ] Ablate label smoothing 0.0 vs 0.05.

### 1.3 Evaluation additions

- [ ] On each fold compute raw and prompt-centred BA.
- [ ] Apply Sinkhorn/marginal balancing on validation predictions and record the effect under balanced accuracy.
- [ ] Run the accepted config with 2 seeds; report mean ± std.

**Gate:** single 9B model beats **0.42–0.45** fold-0 BA and shows a real gain over the 0.3426 probe. If not, stop Track A and move to Stage 3.

---

## Stage 2 — Local prompt-grouped OOF harness

- [ ] Build a local evaluation script/cell that simulates the hidden-test structure on validation folds:
  - recover prompt groups with embedding similarity (~0.70, cap group size 6),
  - centre logits per group,
  - within-family Hungarian assignment for duplicate authors,
  - Sinkhorn balancing (35% train prior + 65% predicted mix; start from `0-721` defaults).
- [ ] Use it as the ruler for every Stage 1/2/3 change; never judge a change from a single leaderboard submission.

---

## Stage 3 — Main path to 0.68+: ensemble + test-time pipeline

- [ ] Choose the public base notebook that fits T4 ×2 / internet-off constraints (e.g. `src/sample/0-776-...` four Bi-Cluster readers, or `0-721-...` stack) and list every attached dataset/model and its size.
- [ ] Verify the runtime and memory budget on T4 ×2 (staged assets, isolated GPU processes, sequential loaders; no HF downloads).
- [ ] Reproduce the public pipeline locally first (or on Kaggle commit path), then add stages one at a time measured by the Stage 2 harness:
  1. multiple intermediate-layer readers (8B/14B/27B; end-token + answer mean; plain + centred heads),
  2. Qwen3-Embedding-8B multi-depth expert,
  3. CPU stylometric/TF-IDF/SVC stack,
  4. test prompt grouping (embedding sim 0.70, up to 6 replies),
  5. group-centred logits + within-family assignment,
  6. Sinkhorn balancing,
  7. sibling residual, typography vetoes, GLM likelihood, guarded Fable return / Sibling Odds,
  8. weight calibration on prompt-grouped OOF.
- [ ] Insert our own Stage 1/2 adapter as a small calibrated member (3–10%) only after OOF shows an improvement.
- [ ] Keep a fallback submission and verify the ~4,000-row rerun path (`KAGGLE_IS_COMPETITION_RERUN`) never takes the 3-row fast path.

---

## Experiment log template

Append one row per experiment. Keep `val_ba` and per-class recall; do not rely on a single fold alone.

| Date | Stage | Change | Config diff | Fold(s) | Probe BA | Val BA | Notes |
|---|---|---|---|---:|---:|---:|---|
| 2026-12-30 | baseline | frozen mean probe | — | 0 | — | 0.3426 | from local notebook output |
| 2026-12-30 | baseline | LoRA r16, 2 ep, lr 1e-5 | — | 0 | 0.3426 | 0.3519 | epoch 2 = 0.3407, early stop; stale scaler |
| 2026-12-30 | serve | Version 4 public | post-trained `Qwen3.5-9B` + fp16 autocast | — | — | 0.279 public | fold-0 `val_ba` 0.3519 did not transfer; Version 1 TF-IDF 0.320 stays selected |

---

## Deadlines and guardrails

- [ ] Join/merge competition by **6 Jan 2027 23:59 UTC**; final submission by **13 Jan 2027 23:59 UTC**.
- All scored code stays in `src/name-that-llm-submit.ipynb`; training notebooks stay off-Kaggle scoring.
- Internet off in the submit notebook; no Hugging Face downloads.
- Exact 18 labels only; validate with `GroupKFold(prompt_id)`.
- Do not wire the submit notebook to an artifact until a full fold or 5-fold OOF beats TF-IDF (0.315) and the fresh-process reload passes.
