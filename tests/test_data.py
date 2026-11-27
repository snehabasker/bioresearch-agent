import csv
import gzip
import io
import tarfile

import httpx
import pytest

from bioagent import data
from bioagent.ddi import DDIGraph


def test_stitch_to_cid():
    assert data.stitch_to_cid("CID000002173") == 2173
    with pytest.raises(ValueError):
        data.stitch_to_cid("C0020649")


@pytest.mark.parametrize("name,ok", [
    ("Aspirin", True), ("Prostaglandin E2", True), ("N-acetylcysteine", True),
    ("2,2-dichloro-N-[1,3-dihydroxy-1-(4-nitrophenyl)propan-2-yl]acetamide", False),
    ("Schembl29557257", False), ("Chloramphenicol-13C6", False), ("CID143", False), ("", False), (None, False),
])
def test_is_clean_name(name, ok):
    assert data.is_clean_name(name) is ok


def test_tidy_stitch_name_drops_unclosed_parenthesis_and_keeps_inner_capitals():
    assert data.tidy_stitch_name("gamma-aminobutyric acid (GABA") == "Gamma-aminobutyric acid"
    assert data.tidy_stitch_name("prostaglandin E2") == "Prostaglandin E2"


def test_choose_names_prefers_readable_stitch_then_pubchem():
    names = data.choose_names([1, 2, 3], {1: "aspirin", 2: "AC1Q6GKY (x"},
                              {1: ("Aspirin", ["Acetylsalicylic acid"]), 2: ("Chloramphenicol", []),
                               3: ("2,2-dichloro-N-acetamide", [])})
    assert names[1] == ("Aspirin", ["Acetylsalicylic acid"])  # duplicate spelling not repeated as alias
    assert names[2][0] == "Chloramphenicol"
    assert names[3][0] == "2,2-dichloro-N-acetamide"  # nothing readable: keep what there is


def test_safe_extract_skips_traversal_and_mac_metadata(tmp_path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name in ("ok.csv", "../evil.csv", "./._ok.csv"):
            info = tarfile.TarInfo(name)
            info.size = 2
            tf.addfile(info, io.BytesIO(b"hi"))
    archive = tmp_path / "a.tar.gz"
    archive.write_bytes(buf.getvalue())
    dest = tmp_path / "out"
    data._safe_extract(archive, dest)
    assert (dest / "ok.csv").exists()
    assert not (tmp_path / "evil.csv").exists() and not (dest / "._ok.csv").exists()


def pubchem_handler(request: httpx.Request) -> httpx.Response:
    if "fastidentity" in request.url.path:
        return httpx.Response(200, json={"IdentifierList": {"CID": [5959, 298]}})
    cids = [int(x) for x in dict(httpx.QueryParams(request.content.decode()))["cid"].split(",")]
    titles = {2244: "Aspirin", 298: "2,2-dichloro-N-[1,3-dihydroxy]acetamide", 5959: "Chloramphenicol"}
    return httpx.Response(200, json={"PropertyTable": {"Properties": [
        {"CID": c, "Title": titles[c]} for c in cids if c in titles]}})


def test_fetch_drug_names_falls_back_to_same_connectivity_record():
    client = httpx.Client(transport=httpx.MockTransport(pubchem_handler))
    names = data.fetch_drug_names([2244, 298], client, pause=0)
    assert names[2244] == ("Aspirin", [])
    assert names[298][0] == "Chloramphenicol"


def test_retry_on_502_then_success(monkeypatch):
    monkeypatch.setattr(data.time, "sleep", lambda s: None)
    calls = iter([httpx.Response(502), httpx.Response(200, json={})])
    assert data._with_retry(lambda: next(calls)).status_code == 200


def test_stream_stitch_names_filters_gzip_stream(tmp_path):
    body = gzip.compress(b"chemical\tname\nCIDm00002244\taspirin\t180\tCC\nCIDm00009999\tother\t1\tC\n"
                         b"CIDs00002244\taspirin stereo\t180\tCC\n")
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, content=body)))
    dest = tmp_path / "names.tsv"
    assert data.stream_stitch_names(client, {2244}, dest) == 1
    assert data.read_stitch_names(dest) == {2244: "aspirin"}


def write_raw(raw):
    raw.mkdir(parents=True)
    (raw / "bio-decagon-combo.csv").write_text(
        "STITCH 1,STITCH 2,Polypharmacy Side Effect,Side Effect Name\n"
        "CID000000002,CID000000001,C1,nausea\nCID000000001,CID000000002,C2,hypotension\n"
        "CID000000001,CID000000003,C1,nausea\n")
    (raw / "bio-decagon-targets.csv").write_text("STITCH,Gene\nCID000000001,10\nCID000000002,20\n")
    (raw / "bio-decagon-ppi.csv").write_text("Gene 1,Gene 2\n10,20\n20,20\n")
    (raw / "stitch_names.tsv").write_text("CIDm00000001\taspirin\nCIDm00000002\tomeprazole\n")
    with gzip.open(raw / "Homo_sapiens.gene_info.gz", "wt") as f:
        f.write("#tax_id\tGeneID\tSymbol\ta\tb\tc\td\te\tdescription\n")
        f.write("9606\t10\tPTGS2\t-\t-\t-\t-\t-\tprostaglandin synthase 2\n")


def test_build_end_to_end_and_load(tmp_path):
    write_raw(tmp_path / "raw")

    def handler(request):
        if "fastidentity" in request.url.path:
            return httpx.Response(404)
        return httpx.Response(200, json={"PropertyTable": {"Properties": [{"CID": 3, "Title": "Simvastatin"}]}})

    counts = data.build(tmp_path, client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert counts == {"drugs": 3, "pairs": 2, "combo_rows": 3, "side_effects": 2, "genes": 2}
    g = DDIGraph.load(tmp_path / "processed")
    assert g.resolve_drug("aspirin") == 1 and g.drug(3) == "Simvastatin"
    assert sorted(g.se(int(s)) for s in g.side_effects(2, 1)) == ["hypotension", "nausea"]
    assert g.interacts(10, 20) and 20 not in g.ppi.get(20, ())  # self-loops dropped
    assert g.gene(20) == "GeneID:20"  # not in NCBI gene_info: placeholder, not a crash
    with open(tmp_path / "processed" / "drugs.csv", encoding="utf-8") as f:
        assert [r["name"] for r in csv.DictReader(f)] == ["Aspirin", "Omeprazole", "Simvastatin"]
    # idempotent: a second build gives the same counts and does not call PubChem again
    offline = httpx.Client(transport=httpx.MockTransport(lambda r: pytest.fail("network on rebuild")))
    assert data.build(tmp_path, client=offline) == counts
