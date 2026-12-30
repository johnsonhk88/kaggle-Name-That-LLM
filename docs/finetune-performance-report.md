# Name That LLM — Fine-Tuning Performance Report

**Date:** 2026-12-30
**Scope:** `src/local/name-that-llm-finetune.ipynb`, `src/colab/name-that-llm-finetune.ipynb`, and the public reference notebooks in `src/sample/`
**Question:** Why do the `src/sample/` notebooks score about 0.68–0.78 while our local/Colab fine-tune scores about 0.32?

---

## 1. Executive summary

The two numbers are not measuring the same thing.

- Our fine-tune is **one** Qwen3.5-9B-Base model with a LoRA r16 adapter and a linear head on mean-pooled last-layer hidden states, trained on the 2,699 competition rows and evaluated with `GroupKFold(prompt_id)` on fold 0.
- The `src/sample/` notebooks are **inference-only ensembles** built from many pre-trained models, adapters, heads and fitted states produced elsewhere (often on extra data). They contain **no training loop**. Their 0.68–0.78 numbers are public Kaggle leaderboard scores of the entire multi-stage pipeline, including test-time transductive post-processing.

Measured on our local run:

| Stage | Balanced accuracy (fold 0) |
|---|---:|
| TF-IDF reference | 0.3152 |
| Frozen mean-pooled linear probe | 0.3426 |
| LoRA epoch 1 | 0.3519 |
| LoRA epoch 2 | 0.3407 (below probe, early stop) |
| Exported bundle | **0.3519** |

The LoRA step added about +0.009 over the probe, within single-fold noise. So our "0.32" is essentially the frozen-probe / TF-IDF level, not evidence that a well-trained 9B fine-tune caps at 0.32.

The sample notebooks show the opposite pattern: even their strong components are far below 0.68 on their own.

| Sample component | Reported score |
|---|---:|
| Starter TF-IDF baseline | ~0.315 |
| LoRA + Adaptive Centering ensemble (`qwen3-embedding-lora-...-ensemble.ipynb`, source version) | 0.541 |
| Six decoder readers alone, prompt-grouped OOF (`0-721`) | 0.550 |
| Author's own 5-backbone two-stage LoRA blend, nested CV offline | 0.6865 (offline) |
| Same blend, public board, plain heads | 0.559–0.560 |
| Same blend + prompt clusters + centred heads | 0.567 |
| Same blend + twin rule | 0.588 |
| Full stacked pipelines (`0-680` → `0-721` → `0-776`) | 0.680–0.776 |

The key evidence is the "What we tried that did not work" table in `0-721` / `0-701`: the same 5-backbone LoRA blend that reached 0.6865 in offline nested CV scored only 0.559–0.560 on the leaderboard. The jump from ~0.56 to 0.68+ came from ensembling many experts and from test-time pipeline stages, not from better single-model fine-tuning.

---

## 2. What `src/sample/` actually contains

- **No fine-tuning.** No `Trainer`, no `trainer.train()`, no SFT loop in any sample notebook. The notebooks only load `.fit()` logistic-regression calibrations and pre-trained assets from attached Kaggle datasets/models. The `0-680` markdown states: "Training and fixed train-feature extraction are performed beforehand."
- **Pre-trained readers and experts**, for example:
  - Qwen3-14B / Qwen3-8B / Llama-3.1-8B / Qwen2.5-14B readers reading intermediate layers (e.g. layer 24) with trained heads; both end-token and answer-token mean pooling.
  - DeBERTa-v3 / StyLometric / TF-IDF / SVC complementary stacks.
  - Qwen3-Embedding-8B 5-fold expert: all 36 layers, learned normalisation at 8 depths, plain and prompt-centred heads, covering 512-token windows, token-weighted document logits, 40% geometric mixture (`0-680`/`0-681`).
  - Qwen3.8-27B GSQ 3-bit classifier (3–6% share inside the parent mixture).
  - Qwen3-27B / Llama / Qwen3-14B / Qwen3-8B NF4 adapters and heads from public datasets.
- **Post-processing and test-time structure exploitation**:
  - Prompt groups recovered from test passages by Qwen3 embedding similarity at threshold 0.70; each Bi-Cluster reader sees up to ~6 replies per inferred prompt (`0-776`).
  - Group-centred logits (subtract the group mean) plus a Gaussian prompt-aware head to remove topic effect.
  - Within-family linear assignment / Hungarian matching to avoid duplicate authors in a prompt group.
  - Sinkhorn marginal balancing because balanced accuracy weights every author equally and the hidden test is not a balanced 18-model grid.
  - Sibling residual model, typography vetoes (spaced em dash, curly apostrophe, em dash), GLM-5.3 / Flash likelihood scoring, guarded Fable return, Sibling Odds (`0-721`).
- **Hidden-test facts documented in `0-721`**:
  - ~4,000 passages; prompts are **not** in train.
  - The number of passages per model differs, and the public/private mix differs; the train grid is not maintained.
  - The notes state that assuming one passage per model per prompt cost **0.13**.
  - Offline prompt-grouped OOF is a diagnostic; a single public leaderboard score is noisy (±0.001–0.002 on repeats; identical code scored 0.720 and 0.721).

---

## 3. Our fine-tune run in detail

### 3.1 Configuration (`src/local/name-that-llm-finetune.ipynb`)

| Setting | Value |
|---|---|
| Backbone | `Qwen/Qwen3.5-9B-Base` (bf16, Blackwell RTX PRO 4500 32 GB) |
| Loader / adapter | Unsloth `FastLanguageModel` + `get_peft_model`; LoRA r=16, alpha=32, dropout=0.05, `FEATURE_EXTRACTION` |
| Target modules | `q,k,v,o,gate,up,down` + `in_proj_qkv,z,a,b,out_proj` |
| Trainable params | 43,352,082 / 7,980,036,626 (0.54%) |
| Head | `StandardScaler(4096) → Linear(4096, 18)`, initialised from LogisticRegression probe (`C=0.01`) |
| Pooling | mean over all non-pad tokens of the final hidden state |
| Prompt | instruction + raw passage + `\n\nAuthor:` |
| Length | `max_length=512`, right padding; train lengths p50=167, p95=319, max=415, truncated=0/2699 |
| Loss | cross-entropy with label smoothing 0.05 |
| Optimiser | AdamW; lr_lora = 1e-5, lr_head = 1e-5; weight decay 0.01; cosine schedule, 5% warmup |
| Schedule | probe first, then up to 2 LoRA epochs; early stop if epoch does not beat probe |
| Batch | 2 per device × grad_accum 4 = effective 8; eval batch 8 |
| Validation | `GroupKFold(5)` on `prompt_id`, fold 0 only (540 val rows; 2,159 train rows) |
| Seed | 42 |
| Gradient checkpointing | enabled in model load (`ft.gradient_checkpointing=True`), but `TrainingArguments(gradient_checkpointing=False)` |

### 3.2 Measured results (local notebook outputs)

- Frozen feature extraction: 2,699 × 4,096 in 106.4 s.
- Probe: **val_ba = 0.3426** (TF-IDF OOF reference 0.3152).
- Trainer: 2,159 train examples, 2 epochs, **540 total steps**.
- Epoch 1: val_ba **0.3519** (new best).
- Epoch 2: val_ba **0.3407** — below probe, training stopped.
- Exported: val_ba **0.3519**, best_epoch 1, temperature 1.8976, seconds 561.2.
- Post-restore check: `restored features vs probe cache: n=32 max_abs=4.9920e+00 mean_abs=1.1505e-01` → warning "adapter restore does not match the frozen probe features".
- Reload check skipped because Unsloth keeps a frozen-weight cache resident; the artifact was not verified in a fresh HF process in that run.
- The 20-step smoke run did not beat the probe either.

### 3.3 What the results mean

- The frozen probe (~0.34) is already slightly above TF-IDF (0.315), so the backbone carries some signal.
- Two epochs of LoRA at 1e-5 changed the validation BA by +0.009 at best, then degraded below the probe. This is not a working fine-tuning signal.
- The exported model's head is still normalised by the **frozen** scaler while the backbone features changed under LoRA; the `max_abs=4.99` warning is direct evidence of that mismatch.

---

## 4. Root causes of the gap

### 4.1 Metric / scope mismatch (largest factor)

Our 0.32–0.35 is fold-0 prompt-grouped validation BA of **one** model. The sample 0.68+ is a **leaderboard** score of a full ensemble with transductive post-processing on a hidden test that has unknown prompts and a different class mix. Comparing them directly is not meaningful.

### 4.2 Weak representation

- Final-layer mean pool of a generative base LM + a single linear layer is a weak style representation for 18-way attribution; the probe is only 0.34.
- Top readers use intermediate layers (L24 / 8 depths), both end-token and answer-token mean pooling, prompt-centred features and embedding-trained backbones (Qwen3-Embedding-8B). They also use extra public data (Open Pool ~198k passages, proxy generations, matched pools).
- Pooling over all tokens includes instruction and topic tokens, diluting author style. Prompt centring subtracts topic effect; we do none of that.

### 4.3 LoRA training is too weak / partly inconsistent

- lr 1e-5, 2 epochs, 540 steps, 0.54% parameters → epoch 1 +0.009, epoch 2 worse than probe, early stop.
- Fixed `feat_mean`/`feat_std` buffers computed on frozen features become stale after adapter updates; features drift by up to 4.99 abs on checked rows.
- Only one pooled vector + one linear head; no prompt-centred head, no multi-depth features, no last-token evidence, no Gaussian prompt-effect correction.
- Minor: `AuthorClassifier` does not pass `num_items_in_batch` to cross-entropy, so gradient accumulation loss normalisation is slightly off; label smoothing 0.05 on balanced classes is mild.

### 4.4 No ensembling

One fold, one seed, one backbone, one head. Top pipelines average 5 folds, multiple depths, 4–6 backbones and multiple seeds.

### 4.5 No transductive test-time pipeline

We do not:
- recover test prompt groups by embedding similarity,
- centre logits within prompt groups,
- run within-family assignment / Hungarian matching,
- apply Sinkhorn marginal balancing for balanced accuracy,
- apply sibling residual / typography invariants / likelihood scoring.

These stages account for the move from ~0.55–0.59 to 0.68–0.78, and the sample notes report that assuming a balanced 18-model grid per test prompt cost 0.13.

### 4.6 No external data / pre-trained assets

We train from the competition rows only. The sample ensembles consume dozens of public trained adapters, checkpoints, encoders, pre-fit heads and corpora.

### 4.7 Verification caveats

Unsloth skipped the in-process reload check; the adapter + head bundle was never re-verified in a fresh Hugging Face process in that run. Also, fold-0 validation is one noisy split.

---

## 5. Direct comparison

| Dimension | Our local/Colab fine-tune | `src/sample/` 0.68+ pipelines |
|---|---|---|
| Training at inference time | Yes, 2-epoch LoRA + head | None; weights/heads pre-fitted and attached |
| Backbones | 1 × Qwen3.5-9B-Base | 4–6 decoders + embedding expert + 27B classifier + encoders |
| Features | final-layer mean pool | intermediate layers / multi-depth, end-token + mean, prompt-centred |
| Training data | 2,699 competition rows | competition + Open Pool / proxy / matched external corpora |
| Folds / seeds | 1 fold, 1 seed | 5 folds × multiple seeds/backbones |
| Head | 1 linear layer on 4,096-d vector | multiple trained heads, Gaussian prompt-aware heads, calibrations |
| Test-time structure | none | prompt-group recovery, centring, assignment, Sinkhorn balancing |
| Post-processing | none | sibling residual, typography vetoes, GLM likelihood, Fable guard |
| Score reported | fold-0 validation BA 0.3519 | public leaderboard 0.680–0.776 |
| Reference code | `src/local/name-that-llm-finetune.ipynb` | `0-680`…`0-776`, `0-721`, etc. |

---

## 6. Conclusion

1. There is no single "sample fine-tune" scoring 0.68. The sample notebooks are pre-trained-asset inference ensembles; their readers alone score ~0.55 OOF, and even a 5-backbone two-stage LoRA blend scored ~0.56 on the leaderboard.
2. Our 0.32–0.35 is a near-frozen probe of one 9B model on one fold. The LoRA step is too weak (lr 1e-5, 2 epochs, 540 steps) and the head normalisation is stale relative to the adapted features.
3. To improve, first make one model actually learn (features, prompt centring, LR/epochs, learnable normalisation) and measure with the prompt-grouped protocol. A realistic single-family target is ~0.50–0.55.
4. Reaching 0.68+ requires the ensemble + transductive test-time pipeline, not more epochs of the current 9B head. See `score-improvement-plan.md`.
