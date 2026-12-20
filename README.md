# Summarization with QLoRA and Llama 2

Does a LoRA adapter change the summary a model writes? Does that change survive a merge? We study these questions separately. The first comparison uses the base model as a control. The second compares generated token IDs before merging and after reloading the saved weights.

These notebooks describe an experimental protocol. We have not established an improvement in summary quality.

## Run the experiment

1. Open the [training notebook in Colab](https://colab.research.google.com/github/awais-akhtar/fine-tuning-work/blob/main/awais_Llama_2_Summarization_on_xsum_using_Lora%20%281%29.ipynb) and select a CUDA runtime. Upload [dataprocess.py](dataprocess.py) to the working directory. For local Jupyter, run `python -m pip install -r requirements.txt` followed by `jupyter lab`.
2. Use an account with access to [Llama 2](https://huggingface.co/meta-llama/Llama-2-7b-hf). Store a read token in Colab Secrets as `HF_TOKEN` and enable notebook access. Locally, supply it through the environment.
3. Run through the cell that prints packed block counts. [PEFT Doctor](https://pypi.org/project/peft-doctor/) checks the environment, estimates QLoRA memory and scans the training configuration and 64 raw training pairs. Notebook inspection runs when the notebook file is present on disk. A nonzero diagnostic exit stops the cell.
4. Review the diagnostics. Set `RUN_TRAINING = True` and rerun from the settings cell. The model-loading cell raises an error if training is disabled. Evaluation writes `outputs/lora-summarizer/eval_results.json`. PEFT Doctor inspects the saved adapter in `outputs/lora-summarizer/adapter`.

Download the adapter and metrics before disconnecting from Colab. In a new runtime, restore the directory or set `HF_ADAPTER_ID` to its path. No notebook uploads weights to the Hub.

## Experimental design

We use the first 1% of the training and validation splits of [XSum](https://huggingface.co/datasets/EdinburghNLP/xsum). These are ordered subsets, not random samples. To substitute another dataset, set `SUMMARY_DATASET` to a dataset ID with both splits and nonempty `document` and `summary` strings.

We concatenate the instruction, document, reference summary and end token for each example. Packing discards the incomplete tail of each preprocessing batch. A 1,024-token block can span documents. Validation loss measures prediction over the entire sequence, including the source text.

We train rank-16 adapters on the query, key, value and output projections for one epoch. The base weights use 4-bit NF4. On one GPU, four accumulation steps give four blocks per full optimizer update at a learning rate of 0.0001.

## Comparisons

- [Base versus adapter](awais_Llama_2_fintuned_on_xsum_testing.ipynb): compare greedy summaries of one maintenance report. Set `HF_MERGED_MODEL_ID` to include a third condition.
- [Clinical triage](model_merge.ipynb) and [billing support](model_merge_llama_adapter.ipynb): each notebook checks the declared base, merges into unquantized weights, reloads the result and reports the first differing token index, starting at zero. Budget memory separately from the 4-bit training estimate.

An exact match applies only to that prompt. Rounding can change decoding. For a quality study, evaluate held-out examples against references and review factual errors separately.

Record model and dataset revisions, package versions, GPU and precision with each run. Clear outputs before committing; ignore rules cannot filter notebook cells. Run offline checks with `python -m unittest`.
