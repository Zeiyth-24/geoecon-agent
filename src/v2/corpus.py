"""Versioned local corpus. Only the explicit build command writes the FTS index."""
import re
import sqlite3
import tempfile
from contextlib import closing
from datetime import date
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
HOME = DATA / "v2"
INDEX = HOME / "passages-v1.sqlite"
PARQUET = DATA / "rag_chunks.parquet"
MODELS = ROOT / "models" / "v2"
DATE = re.compile(r"(?<!\d)\d{1,2}\s*(?:January|February|March|April|May|June|July|August|September|October|November|December)\s*((?:19|20)\d\d)\b", re.I)
SYMBOL = re.compile(r"(?:\b|(?<=ORGANIZATION))(?:WT|G|S|IP|TN|JOB|RD|INF|TNC|S/C)/[A-Z0-9./_-]+", re.I)
COLUMNS = "chunk,source,doc,title,section,category,parties,year,body"
WORDS = re.compile(r"[a-zA-Z][a-zA-Z0-9-]{2,}")
STOP = set("the its for and are under with from this that any between should apa atau dari yang dalam dan pada oleh untuk apakah bagaimana indonesia japan trade".split())


def metadata(body, doc, key):
    header = body[:240]
    found = DATE.search(header)
    year = int(found[1]) if found and int(found[1]) <= date.today().year else None
    match = SYMBOL.search(re.sub(r"WT/REG\s+(?=\d+/)", "WT/REG", header))
    symbol = match[0].rstrip("./") if match else doc
    if not symbol or symbol.endswith("/") or "/" not in symbol:
        symbol = key
    return symbol, year


def build():
    HOME.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=HOME) as tmp:
        target = Path(tmp) / INDEX.name
        with duckdb.connect() as data, closing(sqlite3.connect(target)) as db:
            db.execute(f"CREATE VIRTUAL TABLE docs USING fts5({COLUMNS}, tokenize='unicode61')")
            rows = data.execute("""
                SELECT chunk_id, source, doc_id, title, section, policy_category, parties, year, text
                FROM read_parquet(?) ORDER BY chunk_id
            """, [str(PARQUET)])
            count = 0
            headers = {}
            while batch := rows.fetchmany(1000):
                ready = []
                for chunk, src, doc, title, section, cat, parties, year, body in batch:
                    if src == "wto":
                        key, part = chunk.rsplit("_p", 1)
                        if part == "1":
                            headers[key] = metadata(body, doc, key)
                        doc, year = headers.get(key, (key, None))
                        title = doc
                    else:
                        section = section.replace("Article ARTICLE ", "Article ")
                        if section.startswith("Preamble"):
                            section = "Preamble"
                    ready.append((chunk, src, doc, title, section, cat, parties, year, body))
                db.executemany("INSERT INTO docs VALUES(?,?,?,?,?,?,?,?,?)", ready)
                count += len(batch)
            if not count:
                raise ValueError("Korpus kosong")
            db.execute("INSERT INTO docs(docs) VALUES('optimize')")
            db.execute("CREATE TABLE meta AS SELECT ? AS size, ? AS mtime, ? AS n",
                       (PARQUET.stat().st_size, PARQUET.stat().st_mtime_ns, count))
            db.commit()
        target.replace(INDEX)
    return count


def ready():
    if not INDEX.exists():
        return False
    with closing(sqlite3.connect(INDEX.as_uri() + "?mode=ro", uri=True)) as db:
        size, mtime = db.execute("SELECT size,mtime FROM meta").fetchone()
    return size == PARQUET.stat().st_size and mtime == PARQUET.stat().st_mtime_ns


def terms(text):
    return list(dict.fromkeys(w for w in WORDS.findall(text.lower()) if w not in STOP))[:18]


def search(source, query, *, countries=(), categories=(), limit=16):
    """Parameterised FTS5. Restrict treaty parties by ISO token, never a country substring."""
    if source not in {"tota", "wto"}:
        raise ValueError(source)
    constraints = [f'source:"{source}"']
    if source == "tota":
        for iso in countries:
            if not re.fullmatch("[A-Z]{3}", iso):
                raise ValueError(iso)
            if iso == "EUU":
                constraints.append('(title:"EU" OR title:"European Union" OR title:"EC")')
            else:
                constraints.append(f'parties:"{iso}"')
    if source == "wto" and categories:
        if any(not re.fullmatch("[A-Z]{2,3}", cat) for cat in categories):
            raise ValueError(categories)
        constraints.append("(" + " OR ".join(f'category:"{c}"' for c in categories) + ")")
    tokens = terms(query)
    if not tokens:
        return []
    clause = " AND ".join(constraints + ["{body section title}:(" + " OR ".join(f'"{t}"' for t in tokens) + ")"])
    with closing(sqlite3.connect(INDEX.as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute(f"""SELECT {COLUMNS},bm25(docs,0,0,0,2,5,0,0,0,1) AS rank
                             FROM docs WHERE docs MATCH ? ORDER BY rank,chunk LIMIT ?""", (clause, limit))
        return [dict(row) for row in rows]


if __name__ == "__main__":
    print("Indexed", build(), "chunks in", INDEX)
