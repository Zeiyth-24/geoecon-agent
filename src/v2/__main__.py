import argparse
import json
import shutil
from pathlib import Path

from . import corpus,economy,learn,neural
from .local import CLASSIFIER,SPECIALIST,qwen7,has_adapter


def status():
    return {"llama-completion":bool(shutil.which("llama-completion")), "Qwen 7B":qwen7().is_file(),
            "Qwen 3B classifier":CLASSIFIER.is_file(),"Qwen 3B specialist":SPECIALIST.is_file() or has_adapter(),
            "FTS5 index":corpus.ready(),"SVM":learn.MODEL.is_file(),
            **{v:neural.available(k) for k,v in neural.IDS.items()},
            "WDI snapshots":len(list(economy.SNAPS.glob("*.json")))}


def main():
    p=argparse.ArgumentParser(description="GeoEcon v2")
    sub=p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("prepare")
    sub.add_parser("refresh").add_argument("iso",nargs="+",choices=list(economy.NAMES))
    ask=sub.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--focus")
    ask.add_argument("--partner")
    ask.add_argument("--mode",choices=["local","evidence"],default="local")
    ask.add_argument("--no-neural",action="store_true")
    ask.add_argument("--save",type=Path)
    args=p.parse_args()
    if args.cmd=="prepare":
        if not corpus.ready():
            print("Indexed",corpus.build())
        if not learn.MODEL.is_file():
            print("Trained on",learn.train())
    if args.cmd in ("status","prepare"):
        print(json.dumps(status(),indent=2))
    elif args.cmd=="refresh":
        for iso in args.iso:
            print(economy.refresh(iso))
    else:
        from .engine import analyze
        result=analyze(args.question,args.focus,args.partner,mode=args.mode,use_neural=not args.no_neural,
                       progress=lambda step: print(step["stage"],step["seconds"],"s",flush=True))
        print(result["brief"])
        for item in result["evidence"]:
            print(item["id"],item["title"],item["section"],item.get("excerpt","")[:180])
        print("Audit:",result["audit"])
        for warning in result["warnings"]:
            print(warning)
        if args.save:
            with args.save.open("x") as f:
                json.dump(result,f,indent=2,ensure_ascii=False)


if __name__=="__main__":
    main()
