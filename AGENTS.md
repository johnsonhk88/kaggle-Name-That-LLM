# Name That LLM

Kaggle Featured code competition: 18-way LLM authorship attribution.
Metric is balanced accuracy. Submit **one** notebook.

## Submit code

All scored code lives in `src/name-that-llm-submit.ipynb`.
Do not split the submit path into a Python package.

Kaggle settings: GPU T4 x2, Internet **off**, write `submission.parquet`.

## Training notebooks

Not scored; off-Kaggle only. Five platform shells share one recipe:

- `src/local/name-that-llm-finetune.ipynb` — 32 GB Blackwell.
- `src/colab/name-that-llm-finetune.ipynb` — A100/L4/T4.
- `src/kaggle/name-that-llm-prediction.ipynb` — T4 x2, one fold.
- `src/runpod/name-that-llm-finetune.ipynb` — rented GPU.
- `src/vastai/name-that-llm-finetune.ipynb` — rented GPU.

Shared recipe: Qwen3.5-9B-Base + LoRA r16 + `StandardScaler -> Linear(18)` on **mean-pooled** hidden
states, `max_length=512`, GroupKFold on `prompt_id`. A StandardScaler + LogisticRegression probe on
frozen mean features initializes the head (fold 0 ~0.34); LoRA fine-tunes for up to two epochs at 1e-5 with
early stopping. Training uses `transformers.Trainer`. The Unsloth backend calls
`FastLanguageModel.from_pretrained` and `FastLanguageModel.get_peft_model`; the Transformers backend
uses PEFT on the text backbone. The exported adapter stays loadable by the HF submit path. Mean pooling is required: a frozen-feature
probe scored 0.341, versus 0.228 for the final `Author:` token, which collapsed during training.
Export is adapter + `head.pt` + `label_map.json` + `metrics.json`; see `docs/finetune.md`.
Do not wire the submit notebook until a fold/OOF score beats TF-IDF (`0.315`) and the reload
check passes.

## Conventions

- Exact 18 labels only (`gpt-5.5`, never `gpt5.5`).
- Validate with GroupKFold on `prompt_id`.
- Interactive `test.csv` is 3 rows; hidden rerun is ~4000.
- No Hugging Face downloads in the submit notebook.
- Prefill + class/pointer head only. No generation, no thinking.
- Use `Qwen/Qwen3.5-9B-Base` (language-only), not Instruct.

## Models (final shortlist — do not add others)

| Slot | Model | Kaggle form | Role |
|---|---|---|---|
| 1 | `Qwen/Qwen3.5-9B-Base` + our LoRA + 18-way linear head | Model + Dataset | primary, only model trained on this task |
| 2 | `jaredpalmer/kev-9b` — PEFT LoRA r16 + `head.pt` (0.55 GB, **no base weights**) | Dataset | decision prior; **one base load**, swap adapters |
| 3 | `vllm-sr/d3-mini` — Decision 3.0, 4.54B, Qwen3.5-4B | Model | third expert, only non-9B backbone |
| teacher | `vllm-sr/d3-flash` — Decision 3.0, 8.39B | **off-Kaggle only** | soft labels; 16.8 GB does **not** fit a 16 GB T4 |

- No Qwen3-Reranker. No Drex. `docs/decision-models.md` explains why.
- Kev and d3 are zero-shot out-of-domain here. Probe before believing the index.
- Measured 2026-11-25: d3-mini zero-shot BA 0.064 (label) / 0.067 (desc) vs TF-IDF 0.315; top-3/5/10 are at chance. Slot 3 needs continue-training or it is dropped.
- d3 runs on **one** device (the runtime refuses `device_map` across GPUs). Only `d3-mini` fits a T4.
- Kev fused CUDA kernels and d3 fused linear-attention are not T4-safe; use the Turing fallback.
- Do not merge the Kev adapter into the base in the submit path: `LoadOptions(merge=False)` keeps the base reusable.
- `max_length=512`. d3 truncates nothing — it errors with `max_length_exceeded` instead.

## Study tools

- `tools/d3_zeroshot_probe.py` — d3 `choice` over the 18 labels, label + per-fold desc arms.
- `tools/kev_adapter_probe.py` — Kev pointer head, same folds.
- `tools/drex_zeroshot_probe.py` — prior art only (Open RAIL-M, not on the shortlist).

## Reference only

`src/sample/` is public Kaggle notebooks, not our submit path.
`docs/kaggle-model-import.md` is the base-model attach checklist.
