"""Score human-entered GPT batches. Partial runs show progress only."""
import argparse
import json
from pathlib import Path

from .pilot import LABELS, RUNS, metrics, save_once


def unique_pairs(items):
    result = {}
    for key, val in items:
        if key in result:
            raise ValueError(f"Duplicate answer for {key}")
        result[key] = val
    return result


def read_batch(content, expected):
    obj = json.loads(content, object_pairs_hook=unique_pairs)
    if not isinstance(obj, dict) or set(obj) != set(expected):
        raise ValueError(f"Expected exactly these IDs: {expected}")
    # Abstentions and unknown categories count as incorrect.
    return {k: v if v in LABELS else "INVALID" for k, v in obj.items()}


def score(run: Path):
    key = json.loads((run / "private_key.json").read_text())
    answers = {}
    missing = []
    for i, pos in enumerate(range(0, len(key), 3), start=1):
        batch = run / "answers" / f"{i:02}.json"
        if not batch.exists():
            missing.append(i)
            continue
        answers.update(read_batch(batch.read_text(), list(key)[pos:pos+3]))
    report = {"completed": len(answers), "total": len(key), "pending_batches": missing}
    if not missing:
        gold = [row["gold"] for row in key.values()]
        report["model"] = (run / "model.txt").read_text().strip()
        report["gpt"] = metrics(gold, [answers[k] for k in key])
        report["invalid"] = sum(v == "INVALID" for v in answers.values())
        report["local"] = json.loads((run / "report.json").read_text())["manual_subset_dev"]
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    parser.add_argument("--batch", type=int)
    parser.add_argument("--model")
    parser.add_argument("--response", help="Raw JSON object from one batch")
    args = parser.parse_args()
    run = RUNS / args.run_id
    if run.resolve().parent != RUNS.resolve() or not (run / "private_key.json").is_file():
        parser.error("Unknown run. Use the directory name printed by evals.v2.pilot.")
    if any(x is not None for x in (args.batch, args.model, args.response)):
        if not (args.model and args.model.strip() and args.response and args.batch):
            parser.error("Supply --batch, --model and --response together")
        key = json.loads((run / "private_key.json").read_text())
        start = 3 * (args.batch - 1)
        if not 0 <= start < len(key):
            parser.error("Batch out of range")
        read_batch(args.response, list(key)[start:start+3])
        save_once(run / "model.txt", args.model.strip() + "\n")
        save_once(run / "answers" / f"{args.batch:02}.json", args.response + "\n")
    print(json.dumps(score(run), indent=2))


if __name__ == "__main__":
    main()
