# Fine Tuning Work

This repo is a working notebook collection from practical PEFT, LoRA, QLoRA-style, and Llama 2 summarization experiments.

It is not meant to become another generic fine-tuning framework. Hugging Face, Transformers, PEFT, Accelerate, and bitsandbytes already do that job well. The useful part here is the field experience: what breaks, what needs checking, how adapters are loaded, how datasets are shaped, how much memory a run can need, and what should be validated before a merge or push.

That experience connects with [PEFT Doctor](https://pypi.org/project/peft-doctor/): a small diagnostic tool for fine-tuning workflows.

The notebooks are written as original examples around standard library calls. They do not bundle model weights, private datasets, third-party tutorial code, or copied news/article text. External models and datasets still have their own terms, so check those before training or publishing outputs.

## What Is Here

| File | Purpose |
| --- | --- |
| `awais_Llama_2_Summarization_on_xsum_using_Lora (1).ipynb` | Main LoRA fine-tuning notebook for summarization-style training. |
| `awais_Llama_2_fintuned_on_xsum_testing.ipynb` | Loads the base model, adapter, and merged model paths for comparison testing. |
| `model_merge.ipynb` | Minimal adapter merge flow. |
| `model_merge_llama_adapter.ipynb` | More detailed merge, push, reload, and test walkthrough. |
| `dataprocess.py` | Dataset preprocessing helper for document-summary pairs. |
| `requirements.txt` | Core libraries used by the notebooks. |

## Colab With PEFT Doctor

The main notebook is set up so PEFT Doctor runs before the expensive parts of the fine-tuning job.

Open `awais_Llama_2_Summarization_on_xsum_using_Lora (1).ipynb` in Colab, switch to a GPU runtime, then run the notebook from the top. The first cells install PEFT Doctor from PyPI and run:

```bash
peft-doctor env
peft-doctor notebook-check "awais_Llama_2_Summarization_on_xsum_using_Lora (1).ipynb"
peft-doctor estimate --model meta-llama/Llama-2-7b-hf --seq-len 1024 --batch-size 1 --qlora
```

Before training, the notebook writes a small JSONL probe from the dataset and checks it:

```bash
peft-doctor dataset-doctor peft_doctor_dataset_probe.jsonl --sequence-length 1024
peft-doctor check peft_doctor_train_probe.py --model meta-llama/Llama-2-7b-hf --dataset peft_doctor_dataset_probe.jsonl --explain
```

After training, save the adapter locally and run:

```bash
peft-doctor inspect-adapter outputs/lora-summarizer/adapter
```

That gives the Colab run a simple safety loop: check the runtime, check the notebook, estimate memory, inspect the dataset, inspect the training settings, then inspect the adapter before pushing or merging.

## Setup

Create an environment.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On macOS or Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If you use Llama 2 or push models to the Hugging Face Hub, set your token in the environment.

```powershell
$env:HF_TOKEN = "your_hugging_face_token"
```

```bash
export HF_TOKEN="your_hugging_face_token"
```

The notebooks use this pattern:

```python
import os
from huggingface_hub import login

hf_token = os.getenv("HF_TOKEN")
if hf_token:
    login(token=hf_token)
```

## Flow

1. Start with the summarization notebook and confirm the base model loads.
2. Check the dataset columns and prompt template before tokenizing.
3. Train the LoRA adapter.
4. Load the adapter back on top of the base model and compare output against the base model.
5. Merge the adapter only after the adapter path, dtype, and device map are clear.
6. Reload the merged model and run the same prompt again before pushing it anywhere.

The merge notebooks are deliberately small because merge mistakes are usually simple but expensive: wrong base model, wrong adapter, wrong dtype, or pushing before testing.

## Dataset Helper

`dataprocess.py` expects a dataset with a document column and a summary column. By default those columns are named `document` and `summary`.

```python
from dataprocess import get_preprocessed_dataset

train_dataset = get_preprocessed_dataset(
    dataset_config="xsum",
    tokenizer=tokenizer,
    split="train",
    document_column="document",
    summary_column="summary",
    block_size=2048,
)
```

The helper applies this simple prompt:

```text
Write a short summary of the document below.

Document:
{document}

Summary:
{summary}{eos_token}
```

Then it tokenizes the result and packs tokens into fixed-length chunks for causal language modeling.

## Working with PEFT Doctor

The notebooks point to the checks that are worth automating:

```text
peftdoctor/
|-- dataset_doctor.py
|-- target_module_detector.py
|-- memory_estimator.py
|-- training_config_checker.py
|-- adapter_inspector.py
|-- merge_validator.py
`-- benchmark.py
```

The goal is a command that gives useful warnings before someone starts a long run:

```bash
peft-doctor check \
  --model Qwen/Qwen2.5-0.5B \
  --dataset train.jsonl \
  --batch-size 1 \
  --sequence-length 2048 \
  --learning-rate 2e-4 \
  --explain
```

Example output:

```text
Model family: Qwen2
Recommended target modules:
  q_proj
  k_proj
  v_proj
  o_proj

Estimated VRAM:
  fp16: 5.2 GB
  4-bit QLoRA: 2.1 GB

Dataset formatting: PASS
Sequence length risk: LOW
Learning rate warning: 2e-4 may be high
```

That is the direction: not another training wrapper, but a doctor that catches the boring mistakes before they waste a GPU session.

## Notes Before Running

Llama 2 is a gated model on Hugging Face, so your account needs access before the notebooks can load `meta-llama/Llama-2-7b-hf`.

GPU memory requirements depend heavily on dtype, quantization, sequence length, batch size, and whether the adapter is being trained, loaded, or merged. Treat the notebooks as reproducible starting points, then adjust them to the machine you are actually using.
