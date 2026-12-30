"""Build development data from local sources. Synthetic and weak labels never count as final evaluation."""
import json
import random
import re
from pathlib import Path

import duckdb

from .corpus import DATA, HOME
from .local import CATEGORIES

OUT = HOME / "training"
INTENTS = {
    "legal": ["Apa syarat asal barang untuk ekspor dari {}?", "Pasal mana yang mengatur bea masuk di {}?",
              "Which agreement governs imports in {}?", "Identify the rules of origin for {}.",
              "Bagaimana kewajiban sertifikasi produk di {}?", "Can {} impose a safeguard under these rules?"],
    "economic": ["Hitung pertumbuhan PDB {}.", "Bagaimana tren nilai ekspor {}?",
                 "What is the import share of GDP for {}?", "Compare FDI inflows to {} over time.",
                 "Berapa persen perubahan impor barang {}?", "Report the annual GDP series of {}."],
    "mixed": ["Bagaimana dampak perjanjian terhadap ekspor {}?", "Jelaskan risiko hukum dan ekonomi bagi {}.",
              "Assess the impact of tariffs on {} and possible remedies.", "What trade strategy should {} adopt?",
              "Usulkan strategi diplomasi ekonomi bagi {}.", "Brief the trade ministry of {} on market access."],
}
TOPICS = dict(zip(CATEGORIES, ["technical barriers", "food safety and phytosanitary measures",
    "subsidies and countervailing measures", "dispute settlement", "intellectual property",
    "agriculture", "trade in services", "trade policy review", "anti-dumping", "safeguards",
    "regional trade agreements"], strict=True))


def save(task, split, rows):
    path = OUT / task / f"{split}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows)
    if path.exists() and path.read_text()!=text:
        raise RuntimeError(f"Training data already exists and differs: {path}")
    if not path.exists():
        path.write_text(text)
    print(task, split, len(rows))


def generate():
    rng=random.Random(42)
    with duckdb.connect(str(DATA / "geoecon.duckdb"),read_only=True) as db:
        treaties=db.execute("""
            SELECT wb_id, trim(agreement),date_of_entry_into_force_g::date FROM wb_dta_agreements
            WHERE date_of_entry_into_force_g IS NOT NULL AND date_of_entry_into_force_g::date <= current_date
            ORDER BY wb_id
        """).fetchall()
    known=set()
    for split in ("train","val"):
        intent,rank,nli,wto=[],[],[],[]
        for label,templates in INTENTS.items():
            for country in (["India","Brasil","Chile","Vietnam","Australia","Canada","Singapore","Malaysia"]
                            if split=="train" else ["Brazil","Mexico"]):
                for template in (templates[:4] if split=="train" else templates[4:]):
                    intent.append({"a":template.format(country),"label":label})
        selected=[t for t in treaties if (t[0]%5==0)==(split=="val")]
        for wid,treaty,day in selected:
            _,other,_=rng.choice([x for x in selected if x[1]!=treaty])
            premise=f"{treaty}. Entry into force for goods: {day}."
            for a,b in ((f"When did {treaty} take effect for goods?",f"When did {other} take effect for goods?"),
                        (f"Kapan {treaty} mulai berlaku untuk barang?",f"Kapan {other} mulai berlaku untuk barang?")):
                rank.extend([{"a":a,"b":premise,"label":1},{"a":b,"b":premise,"label":0}])
            for lang in ("en","id"):
                def clause(y):
                    return (f"{treaty} took effect for goods in {y}." if lang=="en" else
                            f"{treaty} berlaku untuk barang sejak tahun {y}.")
                neutral = (f"{treaty} covers services." if lang=="en" else f"{treaty} mencakup jasa.")
                for label,claim in (("entailment",clause(day.year)),("contradiction",clause(day.year+rng.choice([-2,-1,1,2]))),
                                    ("neutral",neutral)):
                    nli.append({"a":premise,"b":claim,"label":label})
        for line in (DATA/"lora"/f"{split}.jsonl").read_text().splitlines():
            r=json.loads(line)
            passage=r["messages"][1]["content"].split("Excerpt:\n",1)[1]
            sig=" ".join(passage.lower().split())
            if sig in known:
                continue
            known.add(sig)
            # Silver supervision only: learn topic-specific retrieval expansion from WTO excerpts.
            prompt=" ".join(passage.split()[:70])
            wto.append({"messages":[{"role":"system","content":"Return search terms for WTO documents in English."},
                                    {"role":"user","content":prompt},
                                    {"role":"assistant","content":json.dumps({"search":TOPICS[r["label"]]})}]})
        for task,rows in (("intent",intent),("rank",rank),("nli",nli),("wto",wto)):
            rng.shuffle(rows)
            save(task,split,rows)


if __name__=="__main__":
    generate()
