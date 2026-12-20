DEFAULT_SUMMARY_PROMPT = (
    "Write a short summary of the document below.\n\n"
    "Document:\n{document}\n\n"
    "Summary:\n{summary}{eos_token}"
)


def _require_columns(dataset, expected_columns):
    available_columns = set(dataset.column_names)
    missing_columns = sorted(set(expected_columns) - available_columns)
    if missing_columns:
        available = ", ".join(dataset.column_names)
        missing = ", ".join(missing_columns)
        raise ValueError(
            f"Missing dataset column(s): {missing}. Available columns: {available}"
        )


def _format_summary_batch(batch, *, document_column, summary_column, eos_token, template):
    rows = []
    for document, summary in zip(batch[document_column], batch[summary_column]):
        if not all(isinstance(value, str) and value.strip() for value in (document, summary)):
            raise ValueError("Each document and summary must contain nonblank text.")
        rows.append(
            template.format(
                document=str(document).strip(),
                summary=str(summary).strip(),
                eos_token=eos_token or "",
            )
        )
    return {"text": rows}


def _pack_fixed_length(batch, *, block_size):
    if block_size < 2:
        raise ValueError("Causal training requires at least two tokens per block.")
    packed = {}
    for name in ("input_ids", "attention_mask"):
        tokens = []
        for sequence in batch.get(name, []):
            tokens.extend(sequence)

        usable = len(tokens) - (len(tokens) % block_size)
        packed[name] = [
            tokens[start : start + block_size]
            for start in range(0, usable, block_size)
        ]

    packed["labels"] = [input_ids.copy() for input_ids in packed["input_ids"]]
    return packed


def get_preprocessed_dataset(
    dataset_config,
    tokenizer,
    split,
    *,
    document_column="document",
    summary_column="summary",
    block_size=2048,
    prompt_template=DEFAULT_SUMMARY_PROMPT,
):
    """Build a packed causal-LM dataset from document/summary rows."""

    import datasets

    raw_dataset = datasets.load_dataset(dataset_config, split=split)
    _require_columns(raw_dataset, [document_column, summary_column])

    formatted = raw_dataset.map(
        lambda batch: _format_summary_batch(
            batch,
            document_column=document_column,
            summary_column=summary_column,
            eos_token=tokenizer.eos_token,
            template=prompt_template,
        ),
        batched=True,
        remove_columns=raw_dataset.column_names,
        desc="Formatting summarization prompts",
    )

    tokenized = formatted.map(
        lambda batch: tokenizer(batch["text"]),
        batched=True,
        remove_columns=["text"],
        desc="Tokenizing prompts",
    )

    return tokenized.map(
        lambda batch: _pack_fixed_length(batch, block_size=block_size),
        batched=True,
        desc=f"Packing into {block_size}-token blocks",
    )
