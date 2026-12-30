"""Resumable diagnostic replay of the original 10 scenarios. No judge or GPT API."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from src.v2 import corpus,engine,local,learn,economy


def run(mode="evidence",limit=10):
    inputs=corpus.ROOT/"evals/golden_scenarios.json"
    # New inputs/code/checkpoints always create a separate run. Never mix old answers.
    assets=[inputs,*sorted((corpus.ROOT/"src/v2").glob("*.py")),corpus.INDEX,learn.MODEL,
            *sorted(economy.SNAPS.glob("*.json")),corpus.DATA/"geoecon.duckdb"]
    if mode=="local":
        assets.extend([local.qwen7(),local.CLASSIFIER,local.SPECIALIST,local.ADAPTER/"adapters.safetensors"])
    meta={str(p.relative_to(corpus.ROOT) if p.is_relative_to(corpus.ROOT) else p.name):
          [p.stat().st_size,p.stat().st_mtime_ns] for p in assets if p.is_file()}
    key=hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()[:12]
    folder=corpus.HOME/"replays"/f"{mode}-{key}"
    folder.mkdir(parents=True,exist_ok=True)
    scenarios=json.loads(inputs.read_text())
    new=0
    rows=[]
    for i,case in enumerate(scenarios):
        path=folder/f"{i:02}.json"
        if not path.exists():
            if new>=limit:
                break
            result=engine.analyze(case["query"],case["focus_country"],case["partner_country"],
                                  mode=mode,use_neural=False)
            with tempfile.NamedTemporaryFile(mode="w",dir=folder,delete=False) as f:
                json.dump(result,f,ensure_ascii=False,indent=2)
            Path(f.name).replace(path)
            new+=1
        result=json.loads(path.read_text())
        rows.append({"scenario":case["scenario_id"],"pred":result["category"],
                     "expected":case["expected_wto_category"],"seconds":result["seconds"],
                     "supported":result["audit"]["supported"],"total":result["audit"]["total"],
                     "tota":sum(d["source"]=="tota" for d in result["evidence"])})
    return {"run":folder.name,"completed":len(rows),"pending":len(scenarios)-len(rows),
            "category_matches":sum(r["pred"]==r["expected"] for r in rows),"rows":rows}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=["evidence","local"],default="evidence")
    p.add_argument("--limit",type=int,default=1,help="Maximum NEW cases in this invocation")
    args=p.parse_args()
    print(json.dumps(run(args.mode,args.limit),indent=2))
