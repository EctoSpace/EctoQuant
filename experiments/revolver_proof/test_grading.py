"""Tests for the graders in run_arms.py (no model).

uv run python -B -m unittest experiments/revolver_proof/test_grading.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_arms as A  # noqa: E402

GOOD = '''Here it is:

```python
import unittest


def count_vowels(text: str) -> int:
    """Count the vowels in text."""
    return sum(ch in "aeiouAEIOU" for ch in text)


class TestCountVowels(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(count_vowels("hello"), 2)

    def test_empty(self):
        self.assertEqual(count_vowels(""), 0)
```
'''


class GradingTest(unittest.TestCase):
    def test_quiz(self):
        self.assertTrue(A.grade_quiz("`should_rebalance`, with a 0.10 threshold", [["should_rebalance"], ["0.10", "0.1"]]))
        self.assertFalse(A.grade_quiz("should_rebalance at 0.15", [["should_rebalance"], ["0.10", "0.1"]]))
        self.assertTrue(A.grade_quiz("SIG_N", [["SIG_N"]]))
        self.assertFalse(A.grade_quiz("SIG_NN", [["SIG_N"]]))
        self.assertTrue(A.grade_quiz("symenv", [["SymEnv"]]))

    def test_style_good(self):
        r = A.grade_style(GOOD)
        self.assertTrue(r["all"], r)

    def test_style_each_rule(self):
        self.assertFalse(A.grade_style(GOOD.replace("text: str", "text"))["hints"])
        self.assertFalse(A.grade_style(GOOD.replace('    """Count the vowels in text."""\n', ""))["docstrings"])
        one = GOOD.replace('    def test_empty(self):\n        self.assertEqual(count_vowels(""), 0)\n', "")
        self.assertFalse(A.grade_style(one)["tests"])
        wrong = A.grade_style(GOOD.replace('count_vowels("hello"), 2', 'count_vowels("hello"), 3'))
        self.assertTrue(wrong["tests"])
        self.assertFalse(wrong["passes"])
        self.assertFalse(A.grade_style("no code here")["all"])

    def test_code_split_over_blocks_counts_together(self):
        split = GOOD.replace("\n\nclass TestCountVowels", "\n```\n\nTests:\n\n```python\nimport unittest\n\nclass TestCountVowels")
        r = A.grade_style(split)
        self.assertEqual(r["blocks"], 2)
        self.assertTrue(r["all"], r)


if __name__ == "__main__":
    unittest.main()
