"""Diagnostic only. Mixed-language scenarios are not a held-out test set."""
import json

from .pilot import ROOT, load, clean_dev, fit_predict


def main():
    scenarios = json.loads((ROOT / "evals/golden_scenarios.json").read_text())
    train, _, _ = clean_dev(load("train"), load("val"))
    examples = [(s["scenario_id"], s["query"], s["expected_wto_category"]) for s in scenarios]
    predictions = fit_predict(train, examples)
    print("scenario,expected," + ",".join(predictions))
    for i, (sid, _, code) in enumerate(examples):
        print(",".join([sid, code] + [v[i] for v in predictions.values()]))
    for name, values in predictions.items():
        print(name, sum(r[2] == v for r, v in zip(examples, values, strict=True)), "/", len(values))


if __name__ == "__main__":
    main()
