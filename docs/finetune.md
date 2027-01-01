# Fine-tuning Qwen3.5-9B for Name That LLM

Five notebooks train the same recipe. They are **not** the scored submission. Do not edit
`src/name-that-llm-submit.ipynb` from these runs.

| Platform | Notebook | Typical GPU |
|---|---|---|
| Local | `src/local/name-that-llm-finetune.ipynb` | RTX PRO 4500 32 GB |
| Colab | `src/colab/name-that-llm-finetune.ipynb` | A100 40 GB / L4 24 GB / T4 16 GB |
| Kaggle | `src/kaggle/name-that-llm-prediction.ipynb` | T4 ×2, 16 GB each |
| RunPod | `src/runpod/name-that-llm-finetune.ipynb` | rented A100 / L40S / RTX 6000 Ada |
| Vast.ai | `src/vastai/name-that-llm-finetune.ipynb` | rented A100 / L40S / RTX 6000 Ada |

The training core is the same in every notebook. Only the install cell, paths, and GPU defaults differ.

**Why the current fold-0 score is ~0.35 and how to improve it:** see
`docs/finetune-performance-report.md` (analysis), `docs/score-improvement-plan.md` (staged plan),
and `docs/next-actions.md` (working checklist and experiment log).

---

## 1. What the run does

| | |
|---|---|
| Backbone | `Qwen/Qwen3.5-9B-Base`, frozen. Language model only, not Instruct. |
| Loader | Unsloth `FastLanguageModel.from_pretrained` + `get_peft_model`, or Hugging Face `Qwen3_5ForConditionalGeneration` + PEFT on the text backbone |
| Adapter | LoRA r16, alpha 32, dropout 0.05, `task_type=FEATURE_EXTRACTION` |
| Target modules | `q,k,v,o,gate,up,down,in_proj_qkv,in_proj_z,in_proj_a,in_proj_b,out_proj` |
| Pooling | mean over all non-pad tokens |
| Head | `StandardScaler(4096) -> Linear(4096, 18)`, initialized by a logistic-regression probe (`C=0.01`) |
| Prompt | instruction + raw passage + `\n\nAuthor:` |
| Length | `max_length=512`, right padding, `use_cache=False` |
| Loss | cross-entropy, label smoothing 0.05 |
| Trainer | `transformers.Trainer`. A subclass sets LoRA lr 1e-5 and head lr 1e-5. Cosine schedule, 5% warmup. |
| Schedule | probe first, then up to 2 LoRA epochs. Training stops if an epoch does not beat the probe. The export keeps the probe head and the initial adapter in that case. |
| Validation | `GroupKFold(5)` on `prompt_id`. Fold 0 is the default. |
| Metric | balanced accuracy selects the checkpoint (greater is better). Eval also logs macro precision, recall, and F1. TF-IDF OOF reference is **0.315**. |

There is no `generate()` call and no chat template. The head reads prefill hidden states and returns 18 logits.

Training is `transformers.Trainer` on both backends. There is no hand-written optimizer loop. The Unsloth backend calls `FastLanguageModel.get_peft_model` with `finetune_vision_layers=False`. The Transformers backend is `NTL_UNSLOTH=0`. If Unsloth fails, the notebook prints the error and uses the Transformers backend. On save, vision and LM-head keys are dropped so the adapter still loads with `PeftModel.from_pretrained` on the text model. Do not use `UnslothTrainer` or `SFTTrainer`; those train next-token loss.

Mean pooling is required. A frozen-feature probe on fold 0 scored **0.341** with mean pooling and **0.228** with the final `Author:` token. Last-token training collapsed to one class.

A measured Unsloth probe on the full fold-0 validation split scored **0.3426**. That is the frozen backbone, not a finished LoRA run. A 20-step smoke did not beat the probe, so early stopping kept the probe head. Do not treat the smoke zip as the model to submit.

---

## 2. What you should see at the end

Local default directory (override with `NTL_OUT`):

```
outputs/finetune/qwen35-9b/
  local-fold0/
    adapter/adapter_config.json
    adapter/adapter_model.safetensors    # ~173 MB, fp32 LoRA
    head.pt
    label_map.json
    train_config.json
    metrics.json
    confusion_matrix.png
    README.md
  local-fold0.zip                        # sibling of the folder, ~161 MB
  local-val_preds.parquet
  local-summary.json
  mlflow.db                              # only if MLflow imported
```

Other platforms use the same layout with `run_name` `colab`, `kaggle`, `runpod`, or `vastai`.

Each fold run also logs the exact fold training and validation slices as MLflow datasets
(`mlflow.log_input`), plus `confusion_matrix.json` — a gold-by-predicted table with the 18
label names — under the run artifacts next to `confusion_matrix.png`. The dataset records
appear in the MLflow Datasets tab and link the run to its GroupKFold split. This is
training-only; the submit notebook does not log to MLflow.

Direct `sqlite://` logging has no HTTP auth. To view that store behind a password, set the
admin login in the shell that starts the UI, then run the script with Bash. `sh` is dash on
this machine and cannot parse the script. Do not put the password in the script, a notebook,
or git. `.env` is already gitignored if you want the exports to persist.

```bash
export MLFLOW_AUTH_ADMIN_USERNAME=admin
export MLFLOW_AUTH_ADMIN_PASSWORD='a long password'
bash src/local/mlflow-ui.sh
```

Open `http://127.0.0.1:5001` and log in with those two values. The script refuses to start
if the password is unset. MLflow 3.18 also needs `MLFLOW_FLASK_SERVER_SECRET_KEY` for CSRF.
If it is unset, the script creates `mlflow-flask-secret` next to `mlflow.db` and does not
print it.

To log to a remote tracking server instead, set `FT.mlflow_uri` or `MLFLOW_TRACKING_URI`
to an `http://` or `https://` URL and set `MLFLOW_TRACKING_USERNAME` and
`MLFLOW_TRACKING_PASSWORD`. If either credential is missing, that run skips MLflow and
does not print the password. A `sqlite://` URI ignores those variables.

Per-epoch Trainer metrics are logged twice at each evaluation: against the training step
(`state.global_step`) as `train_loss` (mean of that epoch's Trainer `loss` logs), `val_loss`
(Trainer `eval_loss`), `val_ba` (Trainer `eval_balanced_accuracy`, the same value as the
printed per-epoch `val_ba`), and macro `val_precision`, `val_recall`, and `val_f1`. The same
values are logged against the epoch number as `epoch_train_loss`, `epoch_val_loss`,
`epoch_val_ba`, `epoch_val_precision`, `epoch_val_recall`, and `epoch_val_f1`. MLflow labels both x-axes "Step";
the `epoch_*` series use epoch numbers 1..N. The final restored-checkpoint summary metrics
are logged one step after the last training step so they do not collide with the per-epoch
`val_ba` curve.

`head.pt` is a dict, not a raw `state_dict`:

| Field | Meaning |
|---|---|
| `state_dict.feat_mean`, `state_dict.feat_std` | StandardScaler buffers, shape `(4096,)` |
| `state_dict["linear.weight"]`, `state_dict["linear.bias"]` | `(18, 4096)` and `(18,)` |
| `pooling` | `"mean"` |
| `scaling` | `"standard"` |
| `temperature` | fitted on validation logits; not applied to the saved probabilities |
| `labels` | the 18 official names, in order |
| `prompt_prefix`, `prompt_suffix` | exact strings used in training |
| `max_length` | 512 |
| `base_model` | `Qwen/Qwen3.5-9B-Base` |
| `probe_ba`, `val_ba`, `fold`, `seed` | provenance |

`adapter_config.json` must say `base_model_name_or_path: Qwen/Qwen3.5-9B-Base`. The notebook rewrites that on save so a local snapshot path does not leak into the artifact.

Unsloth also writes `unsloth_compiled_cache/` in the working directory. It is a kernel cache, it is gitignored, and deleting it is safe. Unsloth recreates it on the next import.

---

## 3. Smoke run versus full fold

Do the smoke run once on a new machine. It checks that the model loads and the backward pass works. It does **not** produce a score to trust.

| | Smoke | Full fold 0 |
|---|---|---|
| How | `SMOKE = True` in the config cell, or `NTL_SMOKE=1` before that cell | `SMOKE` left false |
| Train rows | 64 | ~2,159 (80% of 2,699) |
| Steps | 20, then stop | 2 epochs |
| Val rows | full fold, 540 | full fold, 540 |
| Feature extract | all 2,699 rows, about 2 minutes on 32 GB | same |

On the local notebook these environment variables are read by the config cell. Set them in the shell **before** Jupyter starts, or assign them in that cell before `SMOKE = ...`.

| Variable | Default | Effect |
|---|---|---|
| `NTL_SMOKE` | `0` | `1` forces the 20-step smoke |
| `NTL_OUT` | `outputs/finetune/qwen35-9b` | output directory |
| `NTL_FOLDS` | `0` | comma-separated folds, for example `0,1,2,3,4` |
| `NTL_EPOCHS` | `2` | LoRA epochs after the probe |
| `NTL_UNSLOTH` | `1` | `0` forces the Hugging Face loader |
| `NTL_RELOAD` | `1` on a full run, `0` on a smoke | `1` runs the in-process reload check |

Colab, Kaggle, RunPod, and Vast.ai only read `NTL_SMOKE` (RunPod and Vast.ai also read `NTL_WORKSPACE`). On those notebooks, change `SMOKE`, `FT.folds`, or `FT.epochs` in the config cell. Kaggle is fold 0 only; five folds do not fit one T4 ×2 session.

The in-process reload check compares eight saved probabilities with a freshly loaded adapter. It passes on the Hugging Face loader (`max_abs_diff=0` on the smoke bundle). Unsloth skips it: its frozen-weight cache keeps about 13 GB resident, and a second 9B load runs out of memory. Kaggle also skips it (`reload_check=False`) because a T4 ×2 session cannot spare a second load.

---

## 4. Local setup and run

Target: one 32 GB Blackwell GPU, bf16, batch 2, gradient accumulation 4. Batch 4 does not fit.

### 4.1 One-time environment

From the repo root. Skip `uv venv` if `.venv-9b` already exists.

```bash
cd /path/to/kaggle-Name-That-LLM

uv python install 3.12
uv venv --python 3.12 .venv-9b
uv pip install --python .venv-9b/bin/python 'torch>=2.7,<2.9' \
    --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv-9b/bin/python -r tools/requirements-finetune.txt
```

`uv venv` does not install a `pip` binary. After activating a fresh uv venv, bare `pip` is `/usr/bin/pip` (Debian Python 3.14) and exits with `externally-managed-environment`. Do not pass `--break-system-packages`. That writes into the OS interpreter, not the venv. Always install with `uv pip install --python <venv>/bin/python`, as in the block above.

Install the CUDA 12.8 torch wheel **before** the requirements file. Blackwell (`sm_120`) rejects older torch builds. The requirements file pins `torchao==0.15.0` because that is the torch 2.6–2.9 pair, including `2.8+cu128`. Unsloth 2026.12 otherwise pulls torchao 0.18, whose extension needs torch ≥ 2.12. Do not copy `0.15.0` onto torch 2.10 or newer; the notebooks select the pin from the installed torch.

Confirm the kernel you will actually run:

```bash
.venv-9b/bin/python -c "import torch, transformers, peft; print(torch.__version__, torch.cuda.get_device_capability())"
.venv-9b/bin/python -c "import unsloth; print('unsloth', unsloth.__version__)"
```

If the Unsloth import fails, the notebook still runs. It prints `Unsloth load failed` and uses Hugging Face. This machine's working Unsloth install is `.venv-unsloth` (torch 2.8.0+cu128, Unsloth 2026.12.3, `accelerate==1.15.0`, `torchao==0.15.0`, mlflow, kagglehub). It already matches `tools/requirements-finetune.txt`. `.venv-9b` has the Hugging Face stack and not Unsloth.

`source .venv-unsloth/bin/activate` works. It still has no `pip` binary, so bare `pip` is system Python 3.14. To add packages:

```bash
uv pip install --python .venv-unsloth/bin/python -r tools/requirements-finetune.txt
```

Checked: that command would make no changes to the current `.venv-unsloth`. It does not replace a torch wheel that already satisfies `torch>=2.7,<2.9`.

Qwen3.5's DeltaNet conv is slow without `causal_conv1d`. The PyTorch fallback is correct. On this machine the fast kernel is already installed in `.venv-unsloth` only: `causal-conv1d==1.7.0+cu.12.8.torch.2.8` from Astral's cu128 index. Its cubin has `sm_120`, and a bf16 forward plus backward ran on this RTX PRO 4500. Torch stayed `2.8.0+cu128`. Do not put that package in `tools/requirements-finetune.txt`. That file is shared with T4, and this fused kernel is not a T4 install. Do not `pip install causal-conv1d` from PyPI, and do not run the `pip install git+xformers` line Unsloth prints. A kernel that was already running will not see the new extension until you restart Jupyter and select `Python (ntl-unsloth)`.

```bash
printf 'torch==2.8.0+cu128\n' > /tmp/ntl-torch-constraint.txt
uv pip install --python .venv-unsloth/bin/python \
    --no-deps \
    --constraint /tmp/ntl-torch-constraint.txt \
    --index https://wheels.astral.sh/simple/cu128/ \
    'causal-conv1d==1.7.0+cu.12.8.torch.2.8'
```

Do not `source .venv-9b/bin/activate` on this machine. That script, and `.venv-9b/bin/pip`, still point at `/media/johnsonhk88/Big-Data-Disk1/...`, which is not mounted. After `source`, `python` and `pip` stay `/usr/bin` (Python 3.14). `.venv-9b/bin/python` and `.venv-9b/bin/jupyter` work if you call them by path. This `.venv-9b` was created with `python -m venv`, not `uv venv`; the failure is the stale absolute path, not a missing pip binary.

`.venv` is only for the TF-IDF submit notebook. Do not install the 9B stack into it.

### 4.2 Base model and data

By default the local notebook (`NTL_ALLOW_DOWNLOAD=1`) downloads `Qwen/Qwen3.5-9B-Base` into `hf_cache/qwen3.5-9b-base` during preflight if the snapshot is missing or incomplete (~19 GB, resumable). Set `NTL_ALLOW_DOWNLOAD=0` to stay offline and require an existing complete snapshot.

```bash
ls hf_cache/qwen3.5-9b-base/config.json
ls hf_cache/qwen3.5-9b-base/model.safetensors-0000*-of-00004.safetensors
ls dataset/name-that-llm/train.csv dataset/name-that-llm/test.csv dataset/name-that-llm/sample_submission.parquet
```

You need `config.json`, `tokenizer.json`, and all four shards. A one-shard folder will fail in the preflight cell. To use a snapshot stored elsewhere, symlink only the Base model:

```bash
ln -sfn /path/to/Qwen3.5-9B-Base hf_cache/qwen3.5-9b-base
```

### 4.3 Smoke, then the real fold

Free the GPU first. Another 9B process will OOM this one.

```bash
nvidia-smi
source .venv-unsloth/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NTL_SMOKE=1
# export NTL_ALLOW_DOWNLOAD=0   # uncomment to require a pre-populated hf_cache
jupyter lab src/local/name-that-llm-finetune.ipynb
```

Select the `Python (ntl-unsloth)` kernel. Do not `source .venv-9b/bin/activate` here: that script points at the old disk mount, so Jupyter would be system Python 3.14. For the Hugging Face fallback, call `.venv-9b/bin/jupyter lab src/local/name-that-llm-finetune.ipynb` and select `Python (ntl-9b)`.

Run All. The notebook finds the repo by walking up from the kernel's working directory until it sees `dataset/name-that-llm/train.csv`, so start Jupyter from the repo root. The data cell also loads `test.csv` and `sample_submission.parquet` from that folder. Training still uses `train` only.

A good smoke prints, in order:

1. `missing: []` and whether Unsloth imported.
2. `auto_tune: ... bf16` with batch 2 and accum 4 on a 32 GB GPU.
3. `train shape: (2699, 4)`.
4. `truncated=0/2699` at `max_length=512`.
5. `backward probe ok`.
6. `fold 0 linear probe val_ba=` around **0.34**, above TF-IDF **0.315**.
7. `smoke: stopping after 20 steps`.
8. A zip under `outputs/finetune/qwen35-9b/`.
9. On Unsloth, `skipping the in-process reload check`. On the Hugging Face loader with `NTL_RELOAD=1`, `RELOAD OK`.

Then stop the kernel, unset the smoke flag, and run the real fold:

```bash
unset NTL_SMOKE
export NTL_FOLDS=0
export NTL_EPOCHS=2
jupyter lab src/local/name-that-llm-finetune.ipynb
```

Or leave the environment alone and make sure the config cell still has `SMOKE = os.environ.get("NTL_SMOKE", "0") == "1"` with `NTL_SMOKE` unset.

All five folds:

```bash
export NTL_FOLDS=0,1,2,3,4
```

That is several hours. Fold 0 is the draft artifact. The number to trust before wiring the submit notebook is the 5-fold OOF, not one smoke.

### 4.4 Read the result

Open `outputs/finetune/qwen35-9b/local-summary.json`.

- `probe_ba` is the frozen linear probe. It should be near 0.34.
- `val_ba` is the exported head. If `best_epoch` is 0, LoRA did not beat the probe and the zip is the probe head plus a zero adapter. That is a valid artifact, not a failed save.
- Compare `val_ba` with `0.315`. A single fold is noisy.

---

## 5. Colab

1. Upload `src/colab/name-that-llm-finetune.ipynb`.
2. Runtime → Change runtime type → **A100** (preferred), L4, or T4.
3. Put `train.csv`, `test.csv`, and `sample_submission.parquet` at `MyDrive/name-that-llm/dataset/name-that-llm/`. If any file is missing, the data cell downloads the competition files and saves the missing ones on Drive, so the next runtime does not download again. For the download, add a Colab secret named `KAGGLE_API_TOKEN` (from https://www.kaggle.com/settings/api) and turn on notebook access for this notebook. Join https://www.kaggle.com/competitions/name-that-llm and accept the rules first. A legacy `kaggle.json` at `~/.kaggle/kaggle.json` still works, but `/root/.kaggle` is wiped when the runtime restarts. Do not paste a new `KGAT_...` token into `kaggle.json`. Training uses `train.csv` only. Public `test.csv` is 3 rows.
4. Run All. The install cell pins `transformers==5.17.0`, `peft==0.22.0`, and Unsloth, and selects torchao from the installed torch (`0.15.0` on torch 2.8, including the `+cu128` wheel). It constrains torch so pip cannot replace the CUDA wheel. Restart the runtime when the cell says so, then Run All again.
5. The config cell mounts Drive and downloads `Qwen/Qwen3.5-9B-Base` (~19.3 GB) into `/content/hf_cache`. That cache dies with the runtime. The training bundle is written to Drive at `MyDrive/name-that-llm/outputs/finetune/qwen35-9b/`. The data cell also saves any missing competition files under `dataset/name-that-llm/`.
6. For a smoke, set `SMOKE = True` in the config cell (replace the `os.environ.get` line). Set it back before the full fold.
7. Download `colab-fold0.zip`.

A T4 auto-selects 4-bit QLoRA. Unsloth does not recommend 4-bit Qwen3.5. Prefer A100 or L4 for bf16. L4 24 GB uses bf16, batch 1, accumulation 8.

`FT.folds` is hardcoded to `(0,)`. Edit that tuple for more folds. Colab disconnects do not keep the GPU weights; re-run from the top. The Drive bundle remains.

---

## 6. Kaggle training notebook

This is `src/kaggle/name-that-llm-prediction.ipynb`. It is a training notebook. It is not `src/name-that-llm-submit.ipynb`.

1. On the competition, Code → New Notebook → File → Upload Notebook → this file.
2. Settings: **GPU T4 ×2**. Internet **off** unless the image is missing packages.
3. Add Input → Models → `Qwen/Qwen3.5-9B-Base`. The path must contain `9b-base`. A folder named `Qwen3.5-9B` is the post-trained checkpoint and is rejected. Set `CFG.model2` only if auto-discovery misses a correctly named Base snapshot.
4. Competition data is attached automatically. The notebook expects `train.csv`, `test.csv`, and `sample_submission.parquet` in `/kaggle/input/competitions/name-that-llm/`.
5. If the install cell says transformers, peft, or Unsloth is missing:
   - attach a wheel Dataset and re-run that cell, or
   - turn Internet **on** for this training notebook only and run the install cell it prints.
   - Restart the kernel after a wheel or pip install, then Run All.
6. Smoke: in the config cell, replace `SMOKE = os.environ.get(...)` with `SMOKE = True`. Run All. You want `backward probe ok` and a probe BA near 0.34.
7. Set `SMOKE` back to the env line and Run All for fold 0.
8. Download `kaggle-fold0.zip` from `/kaggle/working/finetune/qwen35-9b/`.

With two T4s, `auto_tune` shards the model (`device_map="auto"`, fp16, batch 1, accumulation 8). If that backward fails, set `FT.force_4bit=True` and use one T4. Unsloth warns against 4-bit Qwen3.5; this is the fallback, not the preferred path.

Kaggle training may use Internet. The scored submit notebook must stay Internet **off**. Do not mix the two settings, and do not copy this notebook over the submit notebook.

---

## 7. RunPod

1. Pod: A100 80 GB, L40S 48 GB, or RTX 6000 Ada 48 GB. Template with PyTorch 2.8 and CUDA 12.8, plus JupyterLab.
2. Attach a network volume at `/workspace`. A pod without that volume loses the bundle when it stops.
3. Upload the repo and the data:

```bash
scp -P <port> -r dataset/name-that-llm root@<pod-host>:/workspace/kaggle-Name-That-LLM/dataset/
```

The notebook looks for `/workspace/kaggle-Name-That-LLM/dataset/name-that-llm/train.csv`, then the current directory, then `kagglehub` if `~/.kaggle/kaggle.json` is present. It also loads `test.csv` and `sample_submission.parquet` from that folder, downloading any missing file when credentials are present.

4. Open `src/runpod/name-that-llm-finetune.ipynb`. The first cell installs the same pins as Colab. Restart the kernel if imports fail, then Run All.
5. Internet must be on for Unsloth and the 19.3 GB base download. `HF_HOME` is `/workspace/hf_cache`, so the download survives a kernel restart.
6. The bundle is `/workspace/outputs/finetune/qwen35-9b/runpod-fold0.zip`.
7. Download it (`runpodctl send <zip>` or JupyterLab), then stop the pod:

```bash
runpodctl stop pod <pod-id>
```

GPU billing continues until the pod stops. `auto_tune` picks bf16 on 22 GB and above. Below 22 GB it selects 4-bit and prints the Unsloth QLoRA warning.

---

## 8. Vast.ai

1. Instance: A100 80 GB, L40S 48 GB, or RTX 6000 Ada 48 GB. Image with torch 2.8, CUDA 12.8, and JupyterLab.
2. Host driver: ≥ 570 for Blackwell, ≥ 550 for Ada/Hopper. An older driver fails before the first forward.
3. Attach a volume at `/workspace` with at least 30 GB free. The config cell prints `free disk` and warns under 30 GB.
4. Upload the repo and `dataset/name-that-llm`, or add `~/.kaggle/kaggle.json`.
5. Open `src/vastai/name-that-llm-finetune.ipynb` and Run All. Smoke the same way as Colab (`SMOKE = True` in the config cell) before the full fold.
6. The bundle is `/workspace/outputs/finetune/qwen35-9b/vastai-fold0.zip`.
7. Download with `scp` or `vastai copy`, then **stop or destroy** the instance.

Vast.ai can preempt the instance. The notebook writes the bundle at the end of the fold, and it keeps the best head in memory until then. A preempt during epoch 2 loses that run. The volume keeps whatever zip was already written.

---

## 9. After any platform

1. Open `metrics.json`. `probe_ba` should be near 0.34. `val_ba` must beat **0.315** before this artifact is a candidate.
2. Check `label_map.json` is the 18 official names (`gpt-5.5`, never `gpt5.5`).
3. Check `adapter/adapter_config.json` has `base_model_name_or_path` equal to `Qwen/Qwen3.5-9B-Base` and `r` equal to 16.
4. Package the **folder** (adapter + `head.pt` + json) with `tools/package_kaggle_model.py` and upload the clean folder as a public Kaggle Model/Dataset when you are ready to attach it. Do not attach it to the submit notebook until a full fold or the 5-fold OOF is trusted.

   ```bash
   python tools/package_kaggle_model.py \
       outputs/finetune/qwen35-9b/local-fold0 \
       --name ntl-qwen35-9b-lora \
       --out /tmp/ntl-upload
   ```

   This writes `/tmp/ntl-upload/ntl-qwen35-9b-lora/` (upload unzipped) and `/tmp/ntl-upload/ntl-qwen35-9b-lora.zip`, skipping `_trainer/` and `.ipynb_checkpoints/`. See [`docs/kaggle-model-import.md`](kaggle-model-import.md#6-fine-tunes-phase-5) for upload options and submit-notebook discovery.
5. Keep the adapter unmerged. The submit path may still need the same base for the Kev adapter.

The submit-side load, when that notebook is wired later, is:

```python
import torch
from transformers import Qwen3_5ForConditionalGeneration
from peft import PeftModel

full = Qwen3_5ForConditionalGeneration.from_pretrained(
    base_dir, dtype=torch.float16, device_map="auto"
)
text = full.model.language_model
full.model.visual = None
full.lm_head = None
text = PeftModel.from_pretrained(text, adapter_dir)
# Do not wrap the forward in torch.autocast(..., dtype=torch.float16).
# On T4 that recasts the Gated DeltaNet float32 matmuls back to fp16.

payload = torch.load(head_path, map_location="cpu", weights_only=True)
# state_dict: feat_mean, feat_std, linear.weight, linear.bias
# Mean-pool the last hidden state over non-pad tokens, then
# (pooled - feat_mean) / feat_std, then the linear layer.
# Use payload["prompt_prefix"] and payload["prompt_suffix"]; do not retype them.
```

---

## 10. Checklist

- [ ] The notebook kernel is the venv you installed (`torch 2.8+cu128` locally).
- [ ] Base snapshot has four shards, or the platform is allowed to download it.
- [ ] `train.csv` loads as 2,699 rows, 18 labels, 150 prompts. `test.csv` and `sample_submission.parquet` load beside it. Training does not use `test`.
- [ ] Smoke prints `backward probe ok` and a probe BA near 0.34.
- [ ] Full fold writes `*-fold0.zip` with `adapter/`, `head.pt`, `label_map.json`, `metrics.json`, and `README.md`.
- [ ] Hugging Face reload prints `RELOAD OK` when you ask for it. Unsloth skipping that check is expected.
- [ ] No `generate()` and no chat template in the notebook.
- [ ] Submit notebook is still unchanged.

---

## 11. Troubleshooting

| Symptom | Fix |
|---|---|
| `CUDA kernels do not run on ...` | The preflight matmul failed on this GPU. Install a torch wheel built for a compatible compute capability (e.g. cu128 or cu130) into the kernel you are running, then restart. An `sm_89` (Ada/L4) GPU is not listed by `get_arch_list()` on CUDA 13 wheels because `sm_86` cubins are binary-compatible with it; the preflight runs a real matmul instead of exact-match checking the list. |
| `` `causal_conv1d_fn` is falling back `` | Speed warning, not a failed probe. `backward probe ok` is still valid. Locally the fast kernel is `causal-conv1d==1.7.0+cu.12.8.torch.2.8` in `.venv-unsloth` (cubin has `sm_120`; bf16 forward and backward ran). Install with `uv pip --python .venv-unsloth/bin/python --no-deps` from `https://wheels.astral.sh/simple/cu128/`, constrain `torch==2.8.0+cu128`, then restart the kernel. If `cuobjdump -lelf` on `causal_conv1d_cuda*.so` has no `sm_120`, uninstall it. Do not `pip install causal-conv1d` from PyPI, and do not add it to `tools/requirements-finetune.txt`. |
| `_POSIX_C_SOURCE` redefined while Triton compiles | Expected noise. uv's Python 3.12 headers define `200809L`; system glibc headers define `202405L`. The kernel still compiles. Ignore it. |
| Unsloth says to `pip install git+xformers` | Do not. xformers `0.0.32.post2` has a broken FA3 path on SM 12.0, so Unsloth leaves Flash Attention off. Bare `pip` hits Debian Python 3.14, and a from-source build can replace the cu128 torch wheel. |
| `externally-managed-environment` from `pip install -r tools/requirements-finetune.txt` | A uv venv has no `pip`, so bare `pip` is Debian Python 3.14. Do not use `--break-system-packages`. Run `uv pip install --python .venv-unsloth/bin/python -r tools/requirements-finetune.txt` (or `.venv-9b/bin/python`). |
| `source .venv-9b/bin/activate` still runs `/usr/bin/python` | `activate` and `.venv-9b/bin/pip` still point at `/media/.../Big-Data-Disk1`, which is not mounted. Call `.venv-9b/bin/python` or `.venv-unsloth/bin/jupyter` by path. Do not trust `source` until those scripts are rewritten. |
| Unsloth / torchao import error | Re-run the install cell so it pins the torchao build that matches the installed torch (`0.15.0` on torch 2.8, `0.16.0` on torch 2.10 + CUDA 12), then restart. Or leave Unsloth missing and use the Hugging Face fallback. |
| `Unsloth load failed` then a normal run | Expected fallback. The adapter is still standard PEFT. |
| Missing shards or tokenizer | `hf_cache/qwen3.5-9b-base` must be a complete snapshot, not one shard. With `NTL_ALLOW_DOWNLOAD=1` (default) preflight downloads `Qwen/Qwen3.5-9B-Base`; with `NTL_ALLOW_DOWNLOAD=0` it raises instead of downloading. |
| `backward probe` loss=nan / `Input X contains NaN` after feature extraction | On pre-Ampere GPUs (V100/T4, sm < 8.0) Qwen3.5's GDN layers cannot use fp16 AMP; Unsloth runs a float32-safe mode. `auto_tune` selects `dtype=fp32` with AMP off. Restart the kernel and rerun from the auto-tune cell. |
| `apply_mask_to_padding_states` RuntimeError: `Expected all tensors to be on the same device ... cuda:0 and cpu` (print shows `input device: cpu`) | Unsloth's `offload_embedding="auto"` moved the input embedding table to CPU RAM; the decoder and hidden states are still on GPU. Do not use `model.get_input_embeddings().weight.device` as the input device. The notebooks use `get_text_device(model)` (first non-CPU parameter of the text tower) for `INPUT_DEVICE`, the probe ids, `AuthorTrainer`, and the reload check. |
| NaN on 2-GPU model-parallel even with `dtype=fp32` | On this host direct CUDA D2D copies between the V100s are corrupt (`ones(cuda:0)*3.5 .to(cuda:1)` returns zeros; `.cpu().to(cuda:1)` is correct). The notebook installs a CPU-staged `send_to_device` workaround before loading and uses `move_to_device()` for mask/label moves. Do not bypass it with direct cross-GPU `.to()`. |
| `train.csv` not found / `User is not authenticated` | On Colab, upload `train.csv`, `test.csv`, and `sample_submission.parquet` to `MyDrive/name-that-llm/dataset/name-that-llm/`, or add a Colab secret `KAGGLE_API_TOKEN` with notebook access on, then rerun the data cell. Accept the competition rules first. A new token is not a `kaggle.json`. On RunPod/Vast.ai, set `KAGGLE_API_TOKEN` or add `~/.kaggle/kaggle.json`. Locally, run from the repo root so `dataset/name-that-llm/` contains all three files. |
| CUDA OOM at batch 4 | On 32 GB use batch 2. `auto_tune` already does this. Do not override it upward. |
| CUDA OOM on 16 GB | `auto_tune` selects 4-bit, batch 1. Unsloth advises against that for Qwen3.5. Prefer a 24 GB+ GPU. |
| QLoRA fails in DeltaNet | Switch to bf16 on 24 GB or more. Do not force 4-bit if bf16 fits. |
| Unsloth reload OOMs | Expected. The notebook skips that check when Unsloth is on. Reload in a fresh Hugging Face process, or set `NTL_UNSLOTH=0` on the local notebook. |
| Kaggle sharded backward fails | Set `FT.force_4bit=True` and use one T4. |
| Kaggle cannot find the base | Attach `Qwen/Qwen3.5-9B-Base`. The path must contain `9b-base`. A folder named `Qwen3.5-9B` is the post-trained checkpoint and is rejected. Set `CFG.model2` only to a Base directory. |
| `SMOKE = True` seems ignored | It must be assigned in the config cell **before** `FinetuneConfig(...)`, or `NTL_SMOKE=1` must already be in the environment. Setting it after that cell does nothing until you re-run the config cell. |
| Head collapses to one class | Confirm `pooling="mean"` and that the probe ran. Last-token pooling is known to fail here. |
| Validation BA near 0.05 | The probe did not fit. Check `feat_mean` / `feat_std` in `head.pt`. The probe should print ~0.34 before LoRA starts. |
| Vast.ai driver too old | Host driver ≥ 570 (Blackwell) or ≥ 550 (Ada/Hopper). |
| `unsloth_compiled_cache/` appeared in the repo | Generated cache. It is gitignored. Delete it if you do not want it in the working tree. |

---

## 12. Out of scope

- Wiring `infer_qwen_classifier` into `src/name-that-llm-submit.ipynb`.
- Kev-9B continue-training and d3-mini continue-training.
- d3-flash distillation.
- Training on 100% of train. These notebooks export a GroupKFold artifact. A final full-data pass is a later step.

Leave the submit notebook alone until a full fold or the 5-fold OOF clearly beats the TF-IDF baseline of 0.315 and you have reloaded that artifact successfully.
