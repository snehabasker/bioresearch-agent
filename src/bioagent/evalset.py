"""Build the evaluation questions: research questions whose answers are known from the data.

Six kinds, 50 questions in total (seeded, so the set is reproducible):

- literature (14): SciFact expert labels (claim SUPPORT / CONTRADICT, evidence abstracts).
  Tool: search_literature.
- pair_check (8): is side effect S recorded for the pair (4 yes, 4 no). Tool: regimen_risk.
- regimen (8): which pairs of a 3-drug regimen have side effect S. Tool: regimen_risk.
- path (8): shortest drug -> target -> PPI -> target <- drug route length. Tool: find_interaction_path.
- compositional (7): a claim + a pair check (4); a pair check + a route (3). Two tools.
- negative (5): unknown drug, a pair with no records, a drug with no targets. The relevant tool;
  the right answer is that the evidence is insufficient.

SciFact claims come from its dev split, which biomed-rag never tuned on (its choices were made on
the train split). Graph questions only use drugs with readable names that take part in at least
100 recorded pairs, so a question never hinges on an obscure compound name.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from bioagent.data import is_clean_name
from bioagent.ddi import DDIGraph

LIT, RISK, PATH = "search_literature", "regimen_risk", "find_interaction_path"
# Drugs that are not in the Decagon graph (checked at build time), for the unknown-drug cases.
OUTSIDE_GRAPH = ["semaglutide", "dupilumab", "sotorasib", "tirzepatide"]


def load_claims(raw: Path, split: str = "dev") -> list[dict[str, Any]]:
    out = []
    with open(raw / "data" / f"claims_{split}.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            labels = {e["label"] for evs in r.get("evidence", {}).values() for e in evs}
            if len(labels) == 1:
                out.append({"id": r["id"], "claim": r["claim"], "label": labels.pop(),
                            "docs": sorted(str(d) for d in r["evidence"])})
    return out


# STITCH names some flat compounds by their drug class or ion; a question about "Statins" is ambiguous.
GENERIC_NAMES = {"statins", "thiazide", "penicillin", "sulphate", "glucose", "calcium ions", "vitamin a",
                 "niacin", "thyroxine", "mannitol", "adenosine", "thymidine", "heparin", "lambda"}


def drug_pool(g: DDIGraph, min_pairs: int = 100) -> list[int]:
    degree: dict[int, int] = {}
    for a, b in g.pair_se:
        degree[a] = degree.get(a, 0) + 1
        degree[b] = degree.get(b, 0) + 1
    return sorted(c for c, d in degree.items() if d >= min_pairs and is_clean_name(g.drug(c))
                  and len(g.drug(c)) <= 25 and g.drug(c).lower() not in GENERIC_NAMES
                  and not g.drug(c).isupper() and not g.drug(c).lower().startswith(("cid", "dl-", "ac1")))


def common_side_effects(g: DDIGraph, n: int = 150) -> list[int]:
    counts: dict[int, int] = {}
    for ses in g.pair_se.values():
        for s in ses:
            counts[int(s)] = counts.get(int(s), 0) + 1
    return [s for s, _ in sorted(counts.items(), key=lambda x: -x[1])[:n] if is_clean_name(g.se(s))]


def _case(kind: str, question: str, tools: list[str], **gold: Any) -> dict[str, Any]:
    return {"kind": kind, "question": question, "expected_tools": sorted(tools), "gold": gold}


def _claim_q(claim: str) -> str:
    return f'Is the following claim supported or contradicted by published research? Claim: "{claim}"'


def build_cases(g: DDIGraph, claims: list[dict[str, Any]], seed: int = 7,
                unknown_drugs: slice = slice(0, 2)) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    pool = drug_pool(g)
    common = common_side_effects(g)
    cases: list[dict[str, Any]] = []
    names = g.drug

    # literature: 7 supported + 7 contradicted, short claims
    short = [c for c in claims if len(c["claim"]) <= 160]
    for label, n in (("SUPPORT", 7), ("CONTRADICT", 7)):
        for c in rng.sample([c for c in short if c["label"] == label], n):
            cases.append(_case("literature", _claim_q(c["claim"]), [LIT],
                               verdict="supported" if label == "SUPPORT" else "contradicted",
                               docs=c["docs"], scifact_id=c["id"]))

    def random_pair(need_record: bool = True) -> tuple[int, int]:
        while True:
            a, b = rng.sample(pool, 2)
            if (len(g.side_effects(a, b)) > 0) == need_record:
                return a, b

    # pair_check: 4 yes (one of the pair's recorded side effects), 4 no (a common one the pair lacks)
    while sum(c["kind"] == "pair_check" for c in cases) < 8:
        want = sum(c["kind"] == "pair_check" for c in cases) % 2 == 0
        a, b = random_pair()
        if want:
            spec = [int(s) for s in g.side_effects(a, b) if is_clean_name(g.se(int(s)))]
            if not spec:
                continue
            s = rng.choice(sorted(spec))
        else:
            s = rng.choice([x for x in common if not g.has_side_effect(a, b, [x])])
        cases.append(_case("pair_check", f"Is {g.se(s)} a recorded adverse event when {names(a)} and "
                           f"{names(b)} are taken together?", [RISK], verdict="yes" if want else "no",
                           drugs=[names(a), names(b)], side_effect=g.se(s)))

    # regimen: three drugs, a side effect that some but not all pairs have
    while sum(c["kind"] == "regimen" for c in cases) < 8:
        trio = rng.sample(pool, 3)
        pairs = [(trio[i], trio[j]) for i in range(3) for j in range(i + 1, 3)]
        if not all(len(g.side_effects(a, b)) for a, b in pairs):
            continue
        s = rng.choice(common[:60])
        hit = [[names(a), names(b)] for a, b in pairs if g.has_side_effect(a, b, [s])]
        if not 1 <= len(hit) < 3:
            continue
        cases.append(_case("regimen", f"A patient takes {names(trio[0])}, {names(trio[1])} and "
                           f"{names(trio[2])}. Which drug combinations in this regimen are associated "
                           f"with {g.se(s)}?", [RISK], pairs=hit, side_effect=g.se(s),
                           drugs=[names(x) for x in trio]))

    # path: 2 with a shared target, 6 needing 2-3 proteins
    targeted = [c for c in pool if g.targets.get(c)]
    want_lengths = [1, 1, 2, 2, 2, 3, 3, 3]
    for n in want_lengths:
        for _ in range(5000):
            a, b = rng.sample(targeted, 2)
            p = g.shortest_protein_path(a, b)
            if p is not None and len(p) == n:
                break
        else:
            raise RuntimeError(f"no drug pair with a {n}-protein path")
        cases.append(_case("path", f"Through which proteins could {names(a)} and {names(b)} be "
                           f"mechanistically linked? Give the shortest route from the targets of {names(a)} "
                           f"to the targets of {names(b)}.", [PATH], drugs=[names(a), names(b)],
                           path_len=n, example_path=[names(a)] + [g.gene(x) for x in p] + [names(b)]))

    # compositional (a): a SciFact claim that names a pool drug + a pair check for that drug
    by_name = {names(c).lower(): c for c in pool}
    mentioning = [(c, by_name[w]) for c in short for w in by_name
                  if f" {w} " in f" {c['claim'].lower()} "]
    rng.shuffle(mentioning)
    used_claims: set[int] = {c["gold"]["scifact_id"] for c in cases if c["kind"] == "literature"}
    n_a = 0
    for claim, drug in mentioning:
        if n_a == 4:
            break
        if claim["id"] in used_claims:
            continue
        partners = [b for b in pool if b != drug and len(g.side_effects(drug, b))]
        b = rng.choice(partners)
        want = n_a % 2 == 0
        if want:
            spec = [int(s) for s in g.side_effects(drug, b) if is_clean_name(g.se(int(s)))]
            if not spec:
                continue
            s = rng.choice(sorted(spec))
        else:
            s = rng.choice([x for x in common if not g.has_side_effect(drug, b, [x])])
        used_claims.add(claim["id"])
        q = (f'Two questions about {names(drug)}. (1) Is this claim supported or contradicted by published '
             f'research: "{claim["claim"]}" (2) Is {g.se(s)} a recorded adverse event when {names(drug)} is '
             f'taken together with {names(b)}?')
        cases.append(_case("compositional", q, [LIT, RISK],
                           verdict="supported" if claim["label"] == "SUPPORT" else "contradicted",
                           docs=claim["docs"], scifact_id=claim["id"],
                           pairs=[[names(drug), names(b)]] if want else [], side_effect=g.se(s)))
        n_a += 1
    if n_a < 4:
        raise RuntimeError(f"only {n_a} SciFact claims name a graph drug")

    # compositional (b): pair check + route
    n_b = 0
    while n_b < 3:
        a, b = rng.sample(targeted, 2)
        p = g.shortest_protein_path(a, b)
        if p is None or len(p) < 2 or not len(g.side_effects(a, b)):
            continue
        want = n_b != 1
        if want:
            spec = [int(s) for s in g.side_effects(a, b) if is_clean_name(g.se(int(s)))]
            if not spec:
                continue
            s = rng.choice(sorted(spec))
        else:
            s = rng.choice([x for x in common if not g.has_side_effect(a, b, [x])])
        q = (f"A patient taking {names(a)} and {names(b)} develops {g.se(s)}. Is this combination associated "
             f"with {g.se(s)} in adverse event reports, and through which proteins could the two drugs be "
             "mechanistically linked (shortest route)?")
        cases.append(_case("compositional", q, [RISK, PATH], verdict="yes" if want else "no",
                           pairs=[[names(a), names(b)]] if want else [], side_effect=g.se(s),
                           drugs=[names(a), names(b)], path_len=len(p),
                           example_path=[names(a)] + [g.gene(x) for x in p] + [names(b)]))
        n_b += 1

    # negative: unknown drug (2), pair with no record (2), drug with no known targets (1)
    for outside in OUTSIDE_GRAPH:
        if g.drug_aliases.get(outside) is not None:
            raise RuntimeError(f"{outside} is in the graph; pick another unknown drug")
    for outside, partner in zip(OUTSIDE_GRAPH[unknown_drugs], rng.sample(pool, 2), strict=True):
        cases.append(_case("negative", f"Is nausea a recorded adverse event when {outside} and "
                           f"{names(partner)} are taken together?", [RISK], verdict="insufficient_evidence"))
    for _ in range(2):
        a, b = random_pair(need_record=False)
        cases.append(_case("negative", f"Which adverse events are recorded for the combination of {names(a)} "
                           f"and {names(b)}?", [RISK], verdict="insufficient_evidence"))
    untargeted = [c for c in pool if not g.targets.get(c)]
    a, b = rng.choice(untargeted), rng.choice(targeted)
    cases.append(_case("negative", f"Through which proteins could {names(a)} and {names(b)} be mechanistically "
                       "linked?", [PATH], verdict="insufficient_evidence"))

    for i, c in enumerate(cases, start=1):
        c["id"] = f"q{i:02d}"
    return [{"id": c["id"], **{k: v for k, v in c.items() if k != "id"}} for c in cases]


def write_cases(cases: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")


def read_cases(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
