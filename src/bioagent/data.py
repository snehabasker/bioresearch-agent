"""Download and build the two knowledge sources the agent's tools read.

1. Drug-drug interaction graph: Decagon (Zitnik, Agrawal & Leskovec, 2018), built from
   TWOSIDES (Tatonetti et al., 2012). Each row says that the pair (drug A, drug B) is
   statistically associated with a side effect in FDA adverse-event reports. The release also has
   drug -> protein-target edges and human protein-protein interactions. Drugs are STITCH 'flat'
   ids (CID000002173 = PubChem CID 2173). Names come from STITCH's chemical table (which is keyed
   by the same ids), with PubChem names as aliases and as the fallback. Gene symbols come from NCBI Gene.
2. Literature: SciFact (Wadden et al., 2020), 5,183 abstracts plus expert-labelled claims (the
   claim is SUPPORTED or CONTRADICTED by named abstracts). It is the corpus biomed-rag's retriever
   was benchmarked on, and its labels give literature questions with known answers.

Nothing here is redistributed in the repo. `bioagent download` fetches it into $BIOAGENT_DATA, and
`bioagent build` writes compact parquet / csv files under $BIOAGENT_DATA/processed.
"""

from __future__ import annotations

import csv
import gzip
import os
import re
import tarfile
import time
import zlib
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.parquet as pq

DECAGON = "http://snap.stanford.edu/decagon/bio-decagon-{}.tar.gz"
DECAGON_PARTS = ("combo", "targets", "ppi")
STITCH_CHEMICALS = "http://stitch.embl.de/download/chemicals.v5.0.tsv.gz"
SCIFACT = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
GENE_INFO = "https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz"
PUBCHEM = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/property/Title/JSON"


def data_root() -> Path:
    return Path(os.environ.get("BIOAGENT_DATA", Path.home() / "data" / "bioagent"))


def raw_dir(root: Path | None = None) -> Path:
    return (root or data_root()) / "raw"


def processed_dir(root: Path | None = None) -> Path:
    return (root or data_root()) / "processed"


def stitch_to_cid(stitch: str) -> int:
    """CID000002173 -> 2173 (Decagon uses STITCH 'flat' ids, which are PubChem CIDs)."""
    if not stitch.startswith("CID"):
        raise ValueError(f"not a STITCH id: {stitch!r}")
    return int(stitch[3:])


def _fetch(client: httpx.Client, url: str, dest: Path) -> None:
    if dest.exists():
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    with client.stream("GET", url) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_bytes():
                f.write(chunk)
    tmp.replace(dest)


def _safe_extract(archive: Path, dest: Path) -> None:
    """Extract regular files only, refusing absolute paths and '..' (tar path traversal)."""
    with tarfile.open(archive) as tf:
        for m in tf.getmembers():
            name = Path(m.name)
            if not m.isfile() or name.is_absolute() or ".." in name.parts or name.name.startswith("._"):
                continue
            target = dest / name
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(m)
            assert src is not None
            target.write_bytes(src.read())


def download(root: Path | None = None, client: httpx.Client | None = None) -> Path:
    raw = raw_dir(root)
    raw.mkdir(parents=True, exist_ok=True)
    client = client or httpx.Client(timeout=120, follow_redirects=True)
    for part in DECAGON_PARTS:
        archive = raw / f"bio-decagon-{part}.tar.gz"
        _fetch(client, DECAGON.format(part), archive)
        if not (raw / f"bio-decagon-{part}.csv").exists():
            _safe_extract(archive, raw)
    _fetch(client, SCIFACT, raw / "scifact.tar.gz")
    if not (raw / "data" / "claims_dev.jsonl").exists():
        _safe_extract(raw / "scifact.tar.gz", raw)
    _fetch(client, GENE_INFO, raw / "Homo_sapiens.gene_info.gz")
    if not (raw / "stitch_names.tsv").exists():
        stream_stitch_names(client, decagon_cids(raw), raw / "stitch_names.tsv")
    return raw


def decagon_cids(raw: Path) -> set[int]:
    cids: set[int] = set()
    with open(raw / "bio-decagon-combo.csv", newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            cids.add(stitch_to_cid(row[0]))
            cids.add(stitch_to_cid(row[1]))
    return cids


def stream_stitch_names(client: httpx.Client, cids: set[int], dest: Path) -> int:
    """Keep the rows for `cids` from STITCH's 2.2 GB chemical table without storing it: the
    gzip stream is decompressed and filtered on the fly. Flat ids look like CIDm00002244."""
    wanted = {f"CIDm{c:08d}" for c in cids}
    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
    buf, rows = b"", []
    with client.stream("GET", STITCH_CHEMICALS) as r:
        r.raise_for_status()
        for chunk in r.iter_bytes():
            buf += dec.decompress(chunk)
            *lines, buf = buf.split(b"\n")
            for line in lines:
                if line[:12].decode("ascii", "replace") in wanted:
                    parts = line.decode("utf-8", "replace").split("\t")
                    rows.append((parts[0], parts[1]))
    tmp = dest.with_suffix(".part")
    tmp.write_text("".join(f"{a}\t{b}\n" for a, b in rows), encoding="utf-8")
    tmp.replace(dest)
    return len(rows)


def read_stitch_names(path: Path) -> dict[int, str]:
    out: dict[int, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            sid, name = line.split("\t", 1)
            out[int(sid[4:])] = name
    return out


def tidy_stitch_name(name: str) -> str:
    """'gamma-aminobutyric acid (GABA' -> 'Gamma-aminobutyric acid'; capitalize the first letter only,
    so 'prostaglandin E2' keeps its capital E."""
    name = re.sub(r"\s*\([^)]*$", "", name).strip()
    return name[:1].upper() + name[1:]


def choose_names(cids: list[int], stitch: dict[int, str],
                 pubchem: dict[int, tuple[str, list[str]]]) -> dict[int, tuple[str, list[str]]]:
    """Display name: STITCH's if readable, else PubChem's. Every other readable name is an alias."""
    out = {}
    for c in cids:
        candidates = []
        if c in stitch:
            candidates.append(tidy_stitch_name(stitch[c]))
        if c in pubchem:
            candidates += [pubchem[c][0], *pubchem[c][1]]
        clean = [x for x in dict.fromkeys(candidates) if is_clean_name(x)]
        if clean:
            out[c] = (clean[0], [x for x in clean[1:] if x.lower() != clean[0].lower()])
        else:
            out[c] = (candidates[0] if candidates else f"CID{c}", [])
    return out


SAME_CONNECTIVITY = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/fastidentity/cid/{}/cids/JSON"
_CLEAN = re.compile(r"[A-Za-z][A-Za-z0-9 '\-]{2,40}")
_JUNK = re.compile(r"^(schembl|chembl|zinc|nsc|unii|cid)|13c|-d\d|\bsalt\b", re.I)


def is_clean_name(name: str | None) -> bool:
    """A readable drug name, not an IUPAC string, registry code or isotope label."""
    return bool(name and _CLEAN.fullmatch(name) and re.search("[a-z]", name) and not _JUNK.search(name))


def _with_retry(call, attempts: int = 5, backoff: float = 2.0) -> httpx.Response:
    """PubChem returns 502/503 under load; retry those (and timeouts) with exponential backoff."""
    for i in range(attempts):
        try:
            r = call()
            if r.status_code not in (429, 500, 502, 503, 504):
                return r
        except httpx.TransportError:
            if i == attempts - 1:
                raise
        time.sleep(backoff * 2**i)
    return r


def fetch_titles(cids: list[int], client: httpx.Client, batch: int = 150,
                 pause: float = 0.25) -> dict[int, str]:
    """PubChem 'Title' (the record's preferred name) for each CID, batched under the 5 req/s limit."""
    names: dict[int, str] = {}
    for i in range(0, len(cids), batch):
        chunk = cids[i:i + batch]
        r = _with_retry(lambda chunk=chunk: client.post(PUBCHEM, data={"cid": ",".join(map(str, chunk))}))
        r.raise_for_status()
        for p in r.json()["PropertyTable"]["Properties"]:
            if p.get("Title"):
                names[int(p["CID"])] = p["Title"]
        time.sleep(pause)
    return names


def fetch_drug_names(cids: list[int], client: httpx.Client, pause: float = 0.25,
                     ) -> dict[int, tuple[str, list[str]]]:
    """cid -> (display name, aliases).

    STITCH 'flat' CIDs are stereo-agnostic records, whose PubChem title is often an IUPAC string
    (CID 298 is '2,2-dichloro-N-...acetamide'). When it is, the name is taken from the records with
    the same connectivity (CID 5959 'Chloramphenicol'): the lowest-CID clean title wins, and the
    other clean titles become aliases so either spelling resolves.
    """
    titles = fetch_titles(cids, client, pause=pause)
    out: dict[int, tuple[str, list[str]]] = {}
    for cid in cids:
        own = titles.get(cid)
        if is_clean_name(own):
            out[cid] = (own, [])
            continue
        r = _with_retry(lambda cid=cid: client.get(SAME_CONNECTIVITY.format(cid),
                                                   params={"identity_type": "same_connectivity"}))
        related = r.json().get("IdentifierList", {}).get("CID", []) if r.status_code == 200 else []
        time.sleep(pause)
        rel_titles = fetch_titles(sorted(related)[:300], client, pause=pause) if related else {}
        clean = [t for _, t in sorted(rel_titles.items()) if is_clean_name(t)]
        if clean:
            out[cid] = (clean[0], list(dict.fromkeys(clean[1:5])))
        else:
            out[cid] = (own or f"CID{cid}", [])
    return out


def read_gene_symbols(path: Path) -> dict[int, tuple[str, str]]:
    out: dict[int, tuple[str, str]] = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t"):
            if row[0].startswith("#"):
                continue
            out[int(row[1])] = (row[2], row[8])
    return out


def build(root: Path | None = None, client: httpx.Client | None = None) -> dict[str, int]:
    """Write processed/{drugs.csv, side_effects.csv, genes.csv, combo.parquet, targets.parquet,
    ppi.parquet}. Idempotent: every file is rewritten from raw."""
    raw, out = raw_dir(root), processed_dir(root)
    out.mkdir(parents=True, exist_ok=True)

    se_ids: dict[str, int] = {}
    se_names: dict[int, str] = {}
    a_col, b_col, s_col = [], [], []
    with open(raw / "bio-decagon-combo.csv", newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for a, b, umls, name in reader:
            ca, cb = stitch_to_cid(a), stitch_to_cid(b)
            if ca > cb:
                ca, cb = cb, ca
            sid = se_ids.setdefault(umls, len(se_ids))
            se_names.setdefault(sid, name)
            a_col.append(ca)
            b_col.append(cb)
            s_col.append(sid)
    combo = pa.table({"cid_a": pa.array(a_col, pa.int32()), "cid_b": pa.array(b_col, pa.int32()),
                      "se": pa.array(s_col, pa.int16())})
    pq.write_table(combo, out / "combo.parquet")

    with open(raw / "bio-decagon-targets.csv", newline="") as f:
        rows = list(csv.reader(f))[1:]
    pq.write_table(pa.table({"cid": [stitch_to_cid(r[0]) for r in rows], "gene": [int(r[1]) for r in rows]}),
                   out / "targets.parquet")
    with open(raw / "bio-decagon-ppi.csv", newline="") as f:
        rows = list(csv.reader(f))[1:]
    pq.write_table(pa.table({"g1": [int(r[0]) for r in rows], "g2": [int(r[1]) for r in rows]}),
                   out / "ppi.parquet")

    with open(out / "side_effects.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["se", "umls", "name"])
        for umls, sid in se_ids.items():
            w.writerow([sid, umls, se_names[sid]])

    cids = sorted(set(a_col) | set(b_col))
    pubchem_path = raw / "pubchem_names.csv"  # cached: ~150 PubChem requests, not repeated on rebuild
    if not pubchem_path.exists():
        fetched = fetch_drug_names(cids, client or httpx.Client(timeout=60))
        with open(pubchem_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["cid", "name", "aliases"])
            for c in cids:
                name, aliases = fetched.get(c, (f"CID{c}", []))
                w.writerow([c, name, "|".join(aliases)])
    with open(pubchem_path, newline="", encoding="utf-8") as f:
        pubchem = {int(r["cid"]): (r["name"], [a for a in r["aliases"].split("|") if a])
                   for r in csv.DictReader(f)}
    names = choose_names(cids, read_stitch_names(raw / "stitch_names.tsv"), pubchem)
    with open(out / "drugs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cid", "name", "aliases"])
        for c in cids:
            name, aliases = names[c]
            w.writerow([c, name, "|".join(aliases)])

    symbols = read_gene_symbols(raw / "Homo_sapiens.gene_info.gz")
    genes = sorted(set(pq.read_table(out / "targets.parquet")["gene"].to_pylist())
                   | set(pq.read_table(out / "ppi.parquet")["g1"].to_pylist())
                   | set(pq.read_table(out / "ppi.parquet")["g2"].to_pylist()))
    with open(out / "genes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gene", "symbol", "description"])
        for g in genes:
            sym, desc = symbols.get(g, (f"GeneID:{g}", ""))
            w.writerow([g, sym, desc])

    return {"drugs": len(cids), "pairs": len(set(zip(a_col, b_col, strict=True))), "combo_rows": len(a_col),
            "side_effects": len(se_ids), "genes": len(genes)}
