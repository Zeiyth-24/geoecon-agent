import json
import tempfile
import unittest
from pathlib import Path

from .pilot import clean_dev, prompts, save_once
from .score import read_batch, score


class TestPilot(unittest.TestCase):
    def test_screening(self):
        text = " ".join(f"token{chr(97+n)}" for n in range(26))
        train = [("orig", text, "SG"), ("copy", text, "SG")]
        val = [("exact", text.upper(), "SG"), ("similar", text + " more", "SG"),
               ("fresh", "completely different text on agriculture and subsidies", "AG")]
        kept, dev, dropped = clean_dev(train, val)
        self.assertEqual(len(kept), 1)
        self.assertEqual(dev, val[-1:])
        self.assertEqual(dropped, {"exact": 1, "similar": 1})

    def test_blind(self):
        prompt, = prompts([("LEAK_ID", "sample excerpt", "LEAK_LABEL")], [0])
        self.assertNotIn("LEAK", prompt)
        self.assertIn("sample excerpt", prompt)

    def test_invalid(self):
        for raw in ['{"a":"TBT","a":"AG"}', '{}', '{"a":"SG","b":"SPS"}']:
            with self.assertRaises(ValueError):
                read_batch(raw, ["a"])
        self.assertEqual(read_batch('{"a":"unknown"}', ["a"]), {"a": "INVALID"})

    def test_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "answers").mkdir()
            key = {str(i): {"gold": "TBT"} for i in range(4)}
            (run / "private_key.json").write_text(json.dumps(key))
            (run / "report.json").write_text('{"manual_subset_dev":{}}')
            (run / "model.txt").write_text("test")
            path = run / "answers/01.json"
            save_once(path, '{"0":"TBT","1":"TBT","2":"DS"}')
            with self.assertRaises(ValueError):
                save_once(path, '{}')
            self.assertEqual(score(run), {"completed": 3, "total": 4, "pending_batches": [2]})
            (run / "answers/02.json").write_text('{"3":"unknown"}')
            self.assertEqual(score(run)["gpt"]["accuracy"], 0.5)
            self.assertEqual(score(run)["invalid"], 1)


if __name__ == "__main__":
    unittest.main()
