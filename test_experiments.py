import json
import unittest
from pathlib import Path

from dataprocess import DEFAULT_SUMMARY_PROMPT, _format_summary_batch, _pack_fixed_length


class ExperimentTests(unittest.TestCase):
    def test_missing_reference(self):
        for value in (None, " ", 0):
            with self.assertRaises(ValueError):
                _format_summary_batch(
                    {"document": ["Text"], "summary": [value]},
                    document_column="document", summary_column="summary",
                    eos_token="</s>", template=DEFAULT_SUMMARY_PROMPT,
                )

    def test_packing_across_documents(self):
        batch = {"input_ids": [[1], [2, 3, 4]], "attention_mask": [[1], [1, 1, 1]]}
        blocks = _pack_fixed_length(batch, block_size=3)
        self.assertEqual(blocks["labels"], [[1, 2, 3]])
        self.assertEqual(blocks["attention_mask"], [[1, 1, 1]])
        with self.assertRaises(ValueError):
            _pack_fixed_length(batch, block_size=1)

    def test_public_notebooks(self):
        for path in Path(__file__).parent.glob("*.ipynb"):
            for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
                if cell["cell_type"] == "code":
                    self.assertFalse(cell["outputs"], path)
                    compile("".join(cell["source"]), str(path), "exec")
