from itertools import chain

import datasets


def get_preprocessed_dataset(
    dataset_config,
    tokenizer,
    split,
    *,
    document_column="document",
    summary_column="summary",
    chunk_size=2048,
):
    """Load a summarization dataset and pack it into causal-LM chunks."""

    class Concatenator(object):
        def __init__(self):
            self.residual = {"input_ids": [], "attention_mask": []}

        def __call__(self, batch):
            concatenated_samples = {
                k: v + list(chain(*batch[k])) for k, v in self.residual.items()
            }
            total_length = len(concatenated_samples[list(concatenated_samples.keys())[0]])
            if total_length >= chunk_size:
                chunk_num = total_length // chunk_size
                result = {
                    k: [
                        v[i : i + chunk_size]
                        for i in range(0, chunk_num * chunk_size, chunk_size)
                    ]
                    for k, v in concatenated_samples.items()
                }
                self.residual = {
                    k: v[(chunk_num * chunk_size) :]
                    for k, v in concatenated_samples.items()
                }
            else:
                result = concatenated_samples
                self.residual = {k: [] for k in concatenated_samples.keys()}
            result["labels"] = result["input_ids"].copy()
            return result

    dataset = datasets.load_dataset(dataset_config, split=split)
    required_columns = {document_column, summary_column}
    missing_columns = required_columns.difference(dataset.features)
    if missing_columns:
        available = ", ".join(dataset.features)
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(
            f"Dataset is missing required column(s): {missing}. "
            f"Available columns: {available}"
        )

    print(f"Type of dataset: {type(dataset[0])}")
    print(f"Keys of dataset: {dataset[0].keys()}")
    print(f"Dataset features: {dataset.features}")
    print(f"Dataset info: {dataset.info}")
    key_counts = {}
    for item in dataset:
        item_keys = item.keys()
        for key in item_keys:
            if key in key_counts:
                key_counts[key] += 1
            else:
                key_counts[key] = 1
    for key, count in key_counts.items():
        print(f"Key: {key}, Count: {count}")



    prompt = "Summarize this document:\n{document}\n---\nSummary:\n{summary}{eos_token}"

    def apply_prompt_template(sample):
        return {
            "text": prompt.format(
                document=sample[document_column],
                summary=sample[summary_column],
                eos_token=tokenizer.eos_token,
            )
        }

    dataset = dataset.map(apply_prompt_template, remove_columns=list(dataset.features))
    print(f"Prompt applied: {dataset[0]}")
    dataset = dataset.map(
        lambda sample: tokenizer(sample["text"]),
        batched=True,
        remove_columns=list(dataset.features),
    ).map(Concatenator(), batched=True)
    print("Concatenator Done!")
    return dataset
