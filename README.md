# Name That LLM

Identify which of **18 frontier LLMs** wrote a short passage.

This is a Kaggle Featured **code competition**: you upload **one notebook**, Kaggle re-runs it internet-off on ~4,000 hidden passages, and scores **balanced accuracy**.

Competition: https://www.kaggle.com/competitions/name-that-llm

| | |
|---|---|
| Submit file | **`src/name-that-llm-submit.ipynb`** (the only scored file) |
| Kaggle settings | GPU **T4 x2**, Internet **off** |
| Output | `submission.parquet` with columns `id`, `model` |
| Metric | Balanced accuracy (mean per-class recall) |
| Current backend | Word+char TF-IDF + LogisticRegression |
| Fine-tune | `src/local`, `src/colab`, `src/kaggle`, `src/runpod`, `src/vastai` — not scored |
| Experts | Qwen3.5-9B-Base LoRA · Kev-9B adapter · d3-mini (Decision 3.0) |
| Teacher only | d3-flash 9B — off-Kaggle soft labels, does not fit a T4 |
| Study | `docs/decision-models.md` — decision models vs this task, not in the submit notebook |
| Deadlines | Join/merge **6 Jan 2027 23:59 UTC**; submit **13 Jan 2027 23:59 UTC** |

Interactive `test.csv` has **3 rows**. The scored rerun has **~4000**. Do not treat a 10-second local/interactive run as proof that the full submit will finish.

---

## 1. What is in this repo

```
dataset/name-that-llm/          train.csv, test.csv, sample_submission.parquet
src/name-that-llm-submit.ipynb  ← upload this to Kaggle
src/local/                      local fine-tuning notebook (32 GB Blackwell)
src/colab/                      Colab fine-tuning notebook (A100/L4/T4)
src/kaggle/                     Kaggle fine-tuning notebook (T4 x2)
src/runpod/                     RunPod fine-tuning notebook
src/vastai/                     Vast.ai fine-tuning notebook
src/sample/                     public reference notebooks (not our submit)
docs/finetune.md                shared recipe, platform matrix, artifact contract
docs/finetune-performance-report.md  why sample 0.68+ beats our 0.32 fine-tune
docs/score-improvement-plan.md  staged plan to improve the score
docs/next-actions.md            working checklist, experiment log, decision gates
docs/kaggle-model-import.md     how to attach Qwen / Kev / d3-mini on Kaggle
docs/phase-0-1.md               current status checklist
docs/decision-models.md         decision models vs this task (Kev, d3; Drex as prior art)
tools/requirements-finetune.txt training-only environment
tools/d3_zeroshot_probe.py      off-Kaggle d3 zero-shot on train.csv
tools/kev_adapter_probe.py      off-Kaggle Kev zero-shot on train.csv
tools/drex_zeroshot_probe.py    prior-art probe (Open RAIL-M, not on the shortlist)
```

Do not split the submit path into extra Python modules. All scored code stays in the one notebook.

---

## 2. Run it locally (optional, before Kaggle)

Use this to check GroupKFold score and that `submission.parquet` is valid. It does **not** replace a Kaggle submit.

```bash
cd /path/to/kaggle-Name-That-LLM

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt jupyter

jupyter notebook src/name-that-llm-submit.ipynb
```

On this machine that `source` does not enter `.venv`. `activate` and `.venv/bin/pip` still point at `/media/johnsonhk88/Big-Data-Disk1/...`, which is not mounted, and `.venv/bin/python` is `/usr/bin/python3` (3.14). Recreate the venv in place before trusting this block. The 9B envs are in section 9; do not install that stack here.

Or run all cells from the repo root without Jupyter:

```bash
# Same caveat: source .venv/bin/activate is a no-op until the venv is recreated.
source .venv/bin/activate
python - << 'PY'
import json
from pathlib import Path
nb = json.loads(Path("src/name-that-llm-submit.ipynb").read_text())
ns = {"__name__": "__main__"}
for cell in nb["cells"]:
    if cell["cell_type"] == "code":
        exec("".join(cell["source"]), ns, ns)
PY
```

You should see:

- `train=(2699, 4) test=(3, 2) models=18 prompts=150`
- 5 GroupKFold scores, then `OOF balanced_accuracy≈0.315`
- `outputs/submission.parquet` (3 rows, columns `id` and `model`)
- `outputs/tfidf_cv.json` and `outputs/t4_stub_status.json`

If `qwen_base` / `kev_adapter` / `d3_model` are `null`, that is expected until those models are attached on Kaggle.

---

## 3. First Kaggle submission (do this now)

Get a scored notebook on the board before touching 9B models.

1. Open https://www.kaggle.com/competitions/name-that-llm and click **Join Competition**. Accept the rules (required before 6 Jan 2027).
2. **Code** → **New Notebook**.
3. File → **Upload notebook** → choose `src/name-that-llm-submit.ipynb`.
4. In notebook settings:
   - Accelerator: **GPU T4 x2** (CPU also works for this TF-IDF stage)
   - Internet: **Off**
   - Persistence / extra inputs: none required yet
5. Confirm competition data is attached. The notebook looks for:
   - `/kaggle/input/competitions/name-that-llm/train.csv`
   - `/kaggle/input/name-that-llm/train.csv`
6. **Save Version** → **Save & Run All**.
7. When it finishes, open the version → **Output** → confirm `submission.parquet`.
8. Click **Submit** on that version.

Interactive run uses 3 test rows (`light: true`) and still runs GroupKFold on all 2,699 train rows (a few minutes). The **Submit** rerun skips CV, fits on all train, and predicts the hidden ~4,000 rows.

Pick this version as a Final Submission later if you need a safe fallback.

---

## 4. Attach the three models (for later 9B work)

Submit notebooks cannot download from Hugging Face. Import them **now** so they are ready when fine-tunes exist.

| Role | Hugging Face | Attach as | Size |
|---|---|---|---|
| Backbone | [Qwen/Qwen3.5-9B-Base](https://huggingface.co/Qwen/Qwen3.5-9B-Base) | Kaggle **Model** (public) | ~18 GB |
| Decision adapter | [jaredpalmer/kev-9b](https://huggingface.co/jaredpalmer/kev-9b) | Kaggle **Dataset** (adapter + `head.pt`, **no base weights**) | 0.55 GB |
| Third expert | [vllm-sr/d3-mini](https://huggingface.co/vllm-sr/d3-mini) | Kaggle **Model** (public) | 9.1 GB |

Use **Base**, not Instruct, not the vision 9B. Do **not** attach `d3-flash` (16.8 GB) — it does not fit one T4 and the d3 runtime refuses to shard across two.

Kev is a PEFT adapter on the frozen base: load Qwen once and swap adapters. Never load a second 18 GB checkpoint.


**Import Qwen**

1. https://www.kaggle.com/models → **New Model**
2. Link `Qwen/Qwen3.5-9B-Base`, keep it public
3. Wait until `config.json` and safetensors finish syncing
4. Competition page → **Models** → Add Model → that variation

**Import Kev** (UI, or Dataset if the adapter files are dropped):

```bash
huggingface-cli download jaredpalmer/kev-9b --local-dir ./hf_cache/kev-9b
kaggle datasets init -p ./hf_cache/kev-9b
# edit dataset-metadata.json: public title such as kev-9b
kaggle datasets create -p ./hf_cache/kev-9b
```

**Import d3-mini**

1. https://www.kaggle.com/models → **New Model**
2. Link `vllm-sr/d3-mini`, keep it public (Apache-2.0)
3. Wait for `decision_config.json`, `readout.safetensors` and both model shards
4. It needs `transformers==5.17.0`; if the Kaggle image is older, attach the offline wheel Dataset too

**Attach to the same notebook**

1. Open `name-that-llm-submit` on Kaggle
2. **Add Input** → Models / Datasets → Qwen3.5-9B-Base + Kev + d3-mini
3. Save & Run All (internet still **off**)
4. Check printed `t4_stub_status.json`:
   - `qwen_base` / `kev_adapter` / `d3_model` should be paths under `/kaggle/input/...`, not `null`
   - predictions stay TF-IDF until the heads are implemented

Full checklist: [`docs/kaggle-model-import.md`](docs/kaggle-model-import.md).

---

## 5. How the submit notebook behaves

| Situation | What runs |
|---|---|
| Local or Kaggle **interactive** (`test.csv` has 3 rows) | GroupKFold CV + TF-IDF fit + 3-row parquet. 9B skipped (`light: true`). |
| Kaggle **Submit** (`KAGGLE_IS_COMPETITION_RERUN` set, ~4000 rows) | No CV. TF-IDF fit on all train. 9B slots are called only if those inputs exist **and** the functions are implemented. Today they still fall back to TF-IDF. |

Rules baked into the notebook:

- Labels must be exactly one of the 18 official names (`gpt-5.5`, never `gpt5.5`)
- No Hugging Face / pip downloads
- No token generation / thinking traces
- Qwen/Kev/d3 inference, when added, must be prefill + class/pointer head, `max_length=512`, sequential on T4 x2

---

## 6. Fine-tune, then come back to the submit notebook

The Qwen3.5-9B LoRA notebooks export a standard PEFT adapter + `head.pt` bundle; `src/name-that-llm-submit.ipynb` loads it when attached.

1. Follow [section 9](#9-fine-tune-qwen35-9b) below, or the full platform steps in [`docs/finetune.md`](docs/finetune.md).
2. Trust a **full fold or 5-fold OOF**, not the 20-step smoke. The frozen probe already scores about **0.34** on fold 0, above TF-IDF **0.315**. A finished LoRA epoch has not been measured yet.
3. Package the exported folder with `tools/package_kaggle_model.py` (see [9.4](#94-read-the-bundle)) and upload the clean folder as a Kaggle Model/Dataset only after that score is trusted.
4. Remaining expert slots: continue-train Kev, continue-train d3-mini only if a probe beats TF-IDF, then fill `infer_kev_decision` / `infer_d3_decision` in the **same** submit notebook. `infer_qwen_classifier` is already wired for the Qwen3.5-9B LoRA adapter.

Kev fused CUDA kernels and d3 fused linear-attention are not T4-safe. Use a Turing DeltaNet fallback (see the GSQ path in `src/sample/0-680-modernbert-lora-sparse-ensemble.ipynb`).

Off-Kaggle teacher: `vllm-sr/d3-flash` (55.8 on the Jev 0.3.2 text board vs d3-mini's 52.6). Apache-2.0, so distilling its probabilities into d3-mini or the Qwen head is allowed. It is **not** a submit-path checkpoint: 16.8 GB BF16 does not fit one T4 and d3 refuses `device_map` across two.

---

## 7. Common failures

| Problem | Fix |
|---|---|
| Submit rejected | File must be named `submission.parquet` (not CSV). Columns exactly `id`, `model`. |
| Invalid label | Use only the 18 names printed in the notebook `LABELS` list. |
| Notebook times out on Submit | Interactive test is 3 rows. Time a ~4000-row path before adding 9B. |
| `FileNotFoundError` for train.csv | Start the notebook from the competition so `name-that-llm` is an input. |
| Internet error on Submit | Settings → Internet **Off**. Attach models/datasets; do not `from_pretrained("Qwen/...")` from the hub. |
| OOM on T4 | One 9B at a time. Load Qwen once, swap adapters (`merge=False`) for Kev; never a second 18 GB checkpoint. |
| `d3` refuses to load | d3 runs on **one** device: pass `device="cuda:0"`, not `device_map` across two T4s. Use d3-mini; d3-flash does not fit. |
| `max_length_exceeded` from d3 | d3 never truncates. Raise the limit or shorten the state; this contest's passages are ~500 tokens, so it should not fire. |

---

## 8. Reference notebooks

`src/sample/` is other people's public code (starter TF-IDF, Qwen embedding ensemble, ~0.680 sparse ensemble). Copy ideas from them; do not submit those files as our entry.

---

## 9. Fine-tune Qwen3.5-9B

Train off the scored notebook. The recipe is prefill only. The Unsloth backend calls
`FastLanguageModel.from_pretrained` and `FastLanguageModel.get_peft_model`. The Transformers
backend loads `Qwen3_5ForConditionalGeneration` and attaches PEFT LoRA r16 to the text backbone.
Both train with `transformers.Trainer`. A `StandardScaler -> Linear(18)` head reads **mean-pooled**
hidden states. `max_length=512`. Validation is GroupKFold on `prompt_id`. There is no generation
and no chat template.

| Platform | Notebook | GPU |
|---|---|---|
| Local | `src/local/name-that-llm-finetune.ipynb` | RTX PRO 4500 32 GB |
| Colab | `src/colab/name-that-llm-finetune.ipynb` | A100 40 GB / L4 24 GB / T4 16 GB |
| Kaggle training | `src/kaggle/name-that-llm-prediction.ipynb` | T4 ×2, fold 0 only |
| RunPod | `src/runpod/name-that-llm-finetune.ipynb` | rented A100 / L40S / RTX 6000 Ada |
| Vast.ai | `src/vastai/name-that-llm-finetune.ipynb` | rented A100 / L40S / RTX 6000 Ada |

Colab, Kaggle, RunPod, and Vast.ai steps are in [`docs/finetune.md`](docs/finetune.md). The local path is below.

Training logs to local SQLite with no password. The MLflow UI is separate and requires an admin login set in the shell, not in the repo. Run it with Bash, not `sh`:

```bash
export MLFLOW_AUTH_ADMIN_USERNAME=admin
export MLFLOW_AUTH_ADMIN_PASSWORD='a long password'
bash src/local/mlflow-ui.sh
```

Then open `http://127.0.0.1:5001` and log in with those two values. Replace the password before you start the server. Do not commit it. A local fold does not need these variables. Full notes are in [`docs/finetune.md`](docs/finetune.md).

### 9.1 Install the training environment

`.venv` is for the TF-IDF submit notebook. The 9B stack goes in `.venv-9b`. From the repo root, skip `uv venv` if that directory already exists:

```bash
uv python install 3.12
uv venv --python 3.12 .venv-9b
uv pip install --python .venv-9b/bin/python 'torch>=2.7,<2.9' \
    --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv-9b/bin/python -r tools/requirements-finetune.txt
```

Install the CUDA 12.8 torch wheel first. Blackwell (`sm_120`) rejects older builds. The requirements file pins `torchao==0.15.0` for this torch 2.8 window so Unsloth does not pull torchao 0.18. A 2.10+ image must not copy that pin; the notebooks select torchao from the installed torch.

```bash
.venv-9b/bin/python -c "import torch; print(torch.__version__, torch.cuda.get_device_capability())"
.venv-9b/bin/python -c "import unsloth; print('unsloth ok')"
```

If Unsloth does not import, the notebook falls back to Hugging Face. On this machine Unsloth is installed in `.venv-unsloth` (torch 2.8.0+cu128, Unsloth 2026.12.3), not in `.venv-9b`. That env already matches `tools/requirements-finetune.txt`. It also has `causal-conv1d==1.7.0+cu.12.8.torch.2.8` (sm_120 cubin, checked). That wheel is local only. Do not add it to the shared requirements file, and do not install it with bare `pip`. Restart Jupyter after installing it. The `_POSIX_C_SOURCE` redefined lines during Triton compile are warnings, not a failed run.

Do not run `pip install` inside a uv venv. `uv venv` does not install pip, so bare `pip` is `/usr/bin/pip` (Debian Python 3.14) and PEP 668 refuses the install. `--break-system-packages` installs into the OS Python, not the venv. Add packages with `uv pip install --python <venv>/bin/python`.

`source .venv-unsloth/bin/activate` works. `source .venv-9b/bin/activate` does not, on this machine: that script and `.venv-9b/bin/pip` still point at `/media/johnsonhk88/Big-Data-Disk1/...`, which is not mounted. After that `source`, `python` is `/usr/bin/python` (3.14). Call `.venv-9b/bin/python` and `.venv-9b/bin/jupyter` by path.

### 9.2 Point at the base model

By default the local notebook (`NTL_ALLOW_DOWNLOAD=1`) downloads `Qwen/Qwen3.5-9B-Base` into `hf_cache/qwen3.5-9b-base` during preflight if the snapshot is missing or incomplete (~19 GB, resumable). Set `NTL_ALLOW_DOWNLOAD=0` to stay offline and require an existing complete snapshot.

```bash
ls hf_cache/qwen3.5-9b-base/config.json
ls hf_cache/qwen3.5-9b-base/model.safetensors-0000*-of-00004.safetensors
ls dataset/name-that-llm/train.csv dataset/name-that-llm/test.csv dataset/name-that-llm/sample_submission.parquet
```

All four shards must be present. To use a snapshot stored elsewhere, symlink only the Base model:

```bash
ln -sfn /path/to/Qwen3.5-9B-Base hf_cache/qwen3.5-9b-base
```

### 9.3 Smoke, then fold 0

```bash
nvidia-smi    # the GPU must be free
source .venv-unsloth/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NTL_SMOKE=1
# export NTL_ALLOW_DOWNLOAD=0   # uncomment to require a pre-populated hf_cache
jupyter lab src/local/name-that-llm-finetune.ipynb
```

Select the `Python (ntl-unsloth)` kernel. Do not `source .venv-9b/bin/activate`: it still points at the old disk mount, so Jupyter would be system Python 3.14. For the Hugging Face fallback, run `.venv-9b/bin/jupyter lab src/local/name-that-llm-finetune.ipynb` and select `Python (ntl-9b)`.

Run All from the repo root. A good smoke prints `missing: []`, a probe balanced accuracy near **0.34** (TF-IDF is **0.315**), `smoke: stopping after 20 steps`, and a zip in `outputs/finetune/qwen35-9b/`. Unsloth skips the in-process reload check; that is expected.

Stop the kernel and run the real fold:

```bash
unset NTL_SMOKE
export NTL_FOLDS=0
export NTL_EPOCHS=2
jupyter lab src/local/name-that-llm-finetune.ipynb
```

All five folds: `export NTL_FOLDS=0,1,2,3,4`. Plan on 30–60 minutes for fold 0 on 32 GB, and several hours for five folds.

### 9.4 Read the bundle

```
outputs/finetune/qwen35-9b/local-fold0/
  adapter/          PEFT LoRA r16, base_model_name_or_path = Qwen/Qwen3.5-9B-Base
  head.pt           feat_mean, feat_std, linear.weight, linear.bias, prompt strings
  label_map.json    the 18 official names
  metrics.json      probe_ba, val_ba, val_precision, val_recall, val_f1, best_epoch
local-fold0.zip
local-summary.json
```

### Package for Kaggle

Clean out `_trainer/` and `.ipynb_checkpoints/`, fix permissions, and build the upload folder + zip:

```bash
python tools/package_kaggle_model.py \
    outputs/finetune/qwen35-9b/local-fold0 \
    --name ntl-qwen35-9b-lora \
    --out /tmp/ntl-upload
```

Outputs:

- Folder: `/tmp/ntl-upload/ntl-qwen35-9b-lora/` (upload this unzipped to Kaggle Models or a Dataset)
- Zip: `/tmp/ntl-upload/ntl-qwen35-9b-lora.zip`

Add `--kaggle-id <your-username>/ntl-qwen35-9b-lora` to also write
`dataset-metadata.json` for `kaggle datasets create -p /tmp/ntl-upload/ntl-qwen35-9b-lora`.
See [`docs/kaggle-model-import.md`](docs/kaggle-model-import.md) for upload and attach steps.

`best_epoch: 0` means LoRA did not beat the probe, so the zip is the probe head plus a zero adapter. That save is valid. It is not yet a reason to edit the submit notebook.

Mean pooling measured **0.341** on a frozen fold-0 probe, versus **0.228** for the final `Author:` token. Do not switch the head to the last token.

Only wire the submit notebook to an artifact whose full fold or 5-fold OOF beats TF-IDF and reloads cleanly. Platform commands, the Kaggle training notebook, and troubleshooting are in [`docs/finetune.md`](docs/finetune.md).
