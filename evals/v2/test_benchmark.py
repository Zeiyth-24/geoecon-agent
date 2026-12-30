import json
import tempfile
import unittest
from pathlib import Path

from .benchmark import (
    evaluate_output,
    load_benchmark_cases,
    paired_bootstrap_ci,
    prepare_gpt_prompt_pack,
    retrieval_metrics,
    score_imported_gpt,
)


class TestControlledBenchmark(unittest.TestCase):
    def test_dataset_integrity_and_bilingual_balance(self):
        cases = load_benchmark_cases()
        self.assertEqual(len(cases), 16)
        langs = [c["language"] for c in cases]
        self.assertEqual(langs.count("id"), 8)
        self.assertEqual(langs.count("en"), 8)
        categories = {c["expected_wto_category"] for c in cases}
        self.assertEqual(len(categories), 11)

    def test_retrieval_metrics_ranking(self):
        ranked = ["wto_other_p1", "DTA-259", "tota_151_c4_a14_p1", "wto_extra_p1"]
        scores = retrieval_metrics(ranked, ["DTA-259", "tota_151_c4"])
        self.assertEqual(scores["recall_at_2"], 0.5)
        self.assertEqual(scores["recall_at_5"], 1.0)
        self.assertEqual(scores["mrr"], 0.5)
        self.assertGreater(scores["ndcg_at_5"], 0.6)

    def test_hallucination_and_groundedness_detection(self):
        case = load_benchmark_cases()[0]
        docs = {"DTA-259": {"title": "Japan - Australia", "section": "WBID 259", "body": "Agreement entry into force (goods): 2015-01-15"}}
        clean = evaluate_output(
            case=case,
            brief_text="- Entered into force on 2015-01-15 with documentary evidence rules [DTA-259]",
            emitted_claims=[("Entered into force on 2015-01-15", "DTA-259")],
            supplied_docs=docs,
            predicted_category="RTA",
            predicted_intent="legal",
            ranked_identifiers=["DTA-259", "tota_151_c4_a14_p1"],
            latency_seconds=4.2,
            has_retrieval_sources=True,
        )
        self.assertEqual(clean["factual_correctness"], 1.0)
        self.assertEqual(clean["groundedness"], 1.0)
        self.assertEqual(clean["hallucination"], 0)

        fabricated = evaluate_output(
            case=case,
            brief_text="- Entered into force on 2014-01-15 with 999 million quota [DTA-259]",
            emitted_claims=[("Entered into force on 2014-01-15 with 999 million quota", "DTA-259")],
            supplied_docs=docs,
            predicted_category="RTA",
            predicted_intent="legal",
            ranked_identifiers=["DTA-259"],
            latency_seconds=4.2,
            has_retrieval_sources=True,
        )
        self.assertEqual(fabricated["groundedness"], 0.0)
        self.assertEqual(fabricated["hallucination"], 1)

    def test_paired_bootstrap_and_blind_gpt_export(self):
        better = [{"case_id": f"c{i}", "factual_correctness": 1.0} for i in range(8)]
        worse = [{"case_id": f"c{i}", "factual_correctness": 0.25} for i in range(8)]
        ci = paired_bootstrap_ci(better, worse, "factual_correctness", iters=500)
        self.assertAlmostEqual(ci["mean_diff"], 0.75)
        self.assertGreater(ci["ci95_low"], 0.5)

        cases = load_benchmark_cases()[:2]
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            pdir = prepare_gpt_prompt_pack(cases, tdir)
            prompt_text = (pdir / f"{cases[0]['case_id']}.txt").read_text(encoding="utf-8")
            self.assertNotIn("DTA-259", prompt_text)
            self.assertNotIn("2015-01-15", prompt_text)

            gpt_file = tdir / "gpt_answers.json"
            gpt_file.write_text(
                json.dumps(
                    {
                        "model": "gpt-external-test",
                        "responses": {
                            cases[0]["case_id"]: {"category": "RTA", "fact1": "2015-01-15 documentary evidence", "fact2": "INSUFFICIENT", "action": "Review"},
                            cases[1]["case_id"]: {"category": "IP", "fact1": "2004-01-01 intellectual property cooperation", "fact2": "INSUFFICIENT", "action": "Review"},
                        },
                    }
                ),
                encoding="utf-8",
            )
            scored = score_imported_gpt(cases, gpt_file)
            self.assertEqual(scored["aggregate"]["status"], "completed_external_gpt")
            self.assertEqual(scored["aggregate"]["wto_classification"]["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
