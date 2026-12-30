# Name That LLM — Next-Action Plan to Improve the Score

**Companion to:** `finetune-performance-report.md`
**Goal:** move from the current ~0.32–0.35 fold-0 single-model baseline toward a competitive leaderboard score (0.68+), with explicit decision gates so we do not spend GPU hours on a recipe that cannot transfer.

---

## Guiding principle

There are two realistic tracks:

- **Track A (own model):** make the single Qwen3.5-9B fine-tune genuinely learn and add prompt-centred inference. Realistic ceiling ~0.50–0.55.
- **Track B (leaderboard):** build/port a multi-model ensemble with test-time transductive stages. This is how 0.68–0.78 was reached.

Do Track A only long enough to get a useful member model and to validate our own components. To reach 0.68+, Track B is required.

---

## Stage 0 — Verify and instrument the current artifact (do first; ~1–2 h)

**Why:** confirm the 0.32–0.35 is the fine-tuned artifact and not an unverified reload or a fallback path.

Actions:
1. Re-run the exported `local-fold0` bundle in a fresh Hugging Face process (`NTL_UNSLOTH=0`, `FT.reload_check=True`) and confirm the validation BA reproduces ~0.3519.
2. Save per-class recall and the confusion matrix from the reloaded model.
3. Confirm what the Kaggle submission actually used (artifact adapter + `head.pt`, or TF-IDF fallback).
4. Log the evaluation protocol: `GroupKFold(5)` on `prompt_id`, fold 0; keep a fixed OOF prediction file for every experiment.

**Gate:** artifact reproduces its validation score within ~0.003. If not, fix export/reload before any modelling work.

---

## Stage 1 — Make one model actually learn (Track A; ~1–2 days GPU)

All experiments on fold 0, same GroupKFold split, same metric. Change one thing at a time.

### 1.1 Fix the head / features
- Extract hidden states from the **last 4–8 layers** (or layer 24, matching the public readers) instead of only the final layer.
- Pool two ways: **last non-pad token** and **mean of passage tokens** (mask out instruction/suffix tokens if practical); concatenate or train separate heads.
- Add a **prompt-centred head**: compute per-`prompt_id` mean feature on training rows, subtract it from both train and val features; blend plain and centred logits (start with 0.5/0.5, tune on fold 0).
- Replace fixed `feat_mean`/`feat_std` buffers with either:
  - a learnable `LayerNorm`/`RMSNorm` inside the head, or
  - a scaler recomputed from the current adapted backbone at each evaluation/checkpoint, or
  - fit scaler per fold on the adapted features of the training split after training and before final head refit.

### 1.2 Fix the optimisation
- Raise learning rates: start LoRA `lr_lora=1e-4` (try 3e-4), head `lr_head=1e-3`.
- Train 3–6 epochs with eval every epoch and keep the best checkpoint (drop the strict "must beat probe at epoch 1 or stop" rule; use patience 2).
- Try a two-phase schedule: (a) freeze backbone, train head only for 1–2 epochs; (b) unfreeze LoRA with lower LR.
- Pass `num_items_in_batch` through `AuthorClassifier.forward` (or set `model_accepts_loss_kwargs = True` correctly) so gradient-accumulation loss normalisation is exact.
- Keep label smoothing low (0.0–0.05) and ablate.

### 1.3 Evaluation additions
- On each fold, also compute **prompt-centred inference**: for each val prompt group, subtract the group mean logit/probability before argmax; report both raw and centred BA.
- Add **Sinkhorn / marginal balancing** on the val predictions to see its effect under the balanced metric.
- Report mean ± std across at least 2 seeds for the final Stage 1 configuration; a single fold is noisy.

**Gate:** a single 9B model with the above beats **0.42–0.45** fold-0 BA (and shows a real gain over the 0.3426 probe). If it cannot, stop Track A and move to Track B.

**Expected after Stage 1:** ~0.40–0.48 single model. Not competitive alone, but a usable ensemble member.

---

## Stage 2 — Scale the single-model track (only if Stage 1 passes; ~2–4 days)

- Add external training data available publicly (Open Pool / proxy generations / matched pools) with prompt-held-out splits; do not leak competition prompts.
- Train 5 folds × 2–3 seeds; save all fold logits and OOF predictions.
- Ensemble fold models (average logits / calibrated probabilities).
- Add prompt-group recovery on validation/test using embeddings (threshold ~0.70, cap group size ~6), group-centred logits, within-family Hungarian assignment, and Sinkhorn marginal balancing.
- Consider a stronger backbone or embedding model for the member: Qwen3-Embedding-8B multi-depth head is the strongest public single expert; Qwen3-14B/27B readers next.

**Expected after Stage 2:** ~0.50–0.58 for a good single-family system. This is the realistic ceiling of "my own fine-tune".

---

## Stage 3 — Reach 0.68+ via ensemble + test-time pipeline (Track B; main effort)

**Why:** the sample evidence shows even a 5-backbone LoRA blend only reaches ~0.56–0.59 on the board; 0.68–0.78 comes from stacking many pre-trained readers/experts and post-processing.

### 3.1 Port or adapt the public ensemble architecture
Start from the highest-scoring public notebook whose structure fits the T4 ×2 / internet-off submit constraints (e.g. the `0-776` four Bi-Cluster readers + cached classifiers + prompt solver + balancing; or `0-721` pipeline with readers + native Qwen3-Embedding expert + GSQ + GLM likelihood).

Key components to have in the submit graph:
1. **Multiple readers**: 8B/14B/27B decoder readers reading intermediate layers, end-token + answer-token mean, plain and prompt-centred heads.
2. **Embedding expert**: Qwen3-Embedding-8B 5-fold multi-depth (40% weight in `0-680` style geometric mixture).
3. **Complementary CPU stack**: TF-IDF / char-ngram / stylometric heads, DeBERTa, SVC prefit pool (low weight, 15%).
4. **Prompt grouping on test**: Qwen3 embedding similarity 0.70, up to 6 replies per inferred prompt.
5. **Centring + assignment**: group-centred logits; within-family Hungarian assignment for duplicate authors.
6. **Balancing**: Sinkhorn on the test probability matrix to target mix (35% train prior + 65% own predicted mix in `0-721`).
7. **Late stages**: sibling residual, typography vetoes, GLM likelihood for GLM-5.3/Flash, guarded Fable return, Sibling Odds.
8. **Calibration/weights**: use published weights where available; otherwise tune on prompt-grouped OOF, not a single leaderboard run.

### 3.2 Insert our own model as one member
- Once Track A/B produces a calibrated adapter + head, add it as a small-weight member (e.g. 3–10%) and verify on prompt-grouped OOF that it improves before touching the board.
- Do not replace the ensemble with our single model; use it as an incremental member.

### 3.3 Validation discipline
- Build a **local prompt-grouped OOF harness** for every stage, including simulated prompt grouping and Sinkhorn, so effects are measurable without burning leaderboard submissions.
- Remember leaderboard noise: treat differences < 0.01 as unproven; do not chase single-run score changes.
- Keep the submit notebook T4 ×2, internet-off compatible: one backbone load at a time, 4-bit/NF4 where published, sequential stages, no HF downloads.

**Potential issue to resolve:** total submit runtime/memory on T4 ×2 (the sample ensembles stage large assets to local disk and run GPU stages in isolated processes). Verify our final notebook fits the Kaggle runtime before the deadline.

---

## Stage 4 — Final checks before submission

- [ ] Reload each exported artifact in a fresh process and reproduce validation logits (fixed export path).
- [ ] All labels match the exact 18 names; `submission.parquet` has columns `id, model`, row order matches `test.csv`.
- [ ] Submit notebook runs on `KAGGLE_IS_COMPETITION_RERUN` with ~4,000 rows; the 3-row public preview path never triggers on the rerun.
- [ ] GPU stage order, memory and estimated runtime verified on T4 ×2 with internet off.
- [ ] Keep a fallback submission (current best public/TF-IDF) if the full pipeline fails.
- [ ] Deadline check: join/merge 6 Jan 2027; submit 13 Jan 2027.

---

## Effort / value ranking (what to do first)

| Priority | Action | Effort | Expected effect |
|---:|---|---|---|
| 1 | Stage 0 verify current artifact + submit path | 1–2 h | Know real baseline; avoid chasing a phantom 0.32 |
| 2 | Stage 1 fix features/LR/epochs/normaliser + centred head | 1–2 days | Single model 0.35 → ~0.42–0.48 |
| 3 | Local prompt-grouped OOF harness with centring + balancing | 0.5–1 day | Enables measuring all later changes |
| 4 | Stage 3 port top public ensemble pipeline | 3–7 days | Main path to 0.68+ |
| 5 | Stage 2 external data + 5-fold/seed ensemble | optional | Adds a useful member / +small gain |
| 6 | Insert own adapter as ensemble member | 1 day | Marginal, requires OOF proof |

**Recommendation:** do Priority 1–3 now, then commit to Priority 4 (ensemble) rather than trying to push the single 9B mean-pool recipe from 0.35 to 0.68, which the public evidence shows is not achievable with fine-tuning alone.
