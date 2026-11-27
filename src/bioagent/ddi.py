"""The drug-drug interaction graph behind `regimen_risk` and `find_interaction_path`.

Nodes are drugs (PubChem CIDs) and human proteins (NCBI Gene ids). There are three edge kinds:

- drug -- drug, labelled with side effects: the pair is associated with that adverse event in
  FDA reports (TWOSIDES, via Decagon). That is a statistical association, not a mechanism or a
  dose-dependent risk, and the tool output says so.
- drug -> protein: the drug's known targets.
- protein -- protein: physical or functional interactions in the human interactome.

Side effects are ranked by how *distinctive* they are: the share of all recorded pairs that have
them. 'Nausea' is recorded for a third of all pairs and says little about a particular pair, while
a side effect seen in 0.1% of pairs is a sharper signal. (Decagon also ships single-drug side
effects, which would allow 'not explained by either drug alone', but its single-drug and
combination vocabularies share no codes, so that comparison is impossible here.)

Every fact the agent states about the graph can be re-checked with `has_side_effect`,
`is_target` and `interacts`. The verifier in `check.py` uses them.
"""

from __future__ import annotations

import csv
import difflib
import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


class UnknownEntity(LookupError):
    def __init__(self, kind: str, name: str, suggestions: list[str]):
        self.kind, self.name, self.suggestions = kind, name, suggestions
        hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
        super().__init__(f"No {kind} named {name!r} in the interaction graph.{hint}")


def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()


@dataclass
class DDIGraph:
    drug_names: dict[int, str]
    se_names: dict[int, str]
    gene_symbols: dict[int, str]
    pair_se: dict[tuple[int, int], np.ndarray]  # (cid_lo, cid_hi) -> sorted side-effect ids
    targets: dict[int, frozenset[int]]  # drug -> genes
    ppi: dict[int, frozenset[int]]  # gene -> genes
    drug_aliases: dict[str, int] = field(default_factory=dict)
    se_index: dict[str, list[int]] = field(default_factory=dict)
    gene_index: dict[str, int] = field(default_factory=dict)
    _se_pairs: dict[int, int] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if not self.drug_aliases:
            for cid, name in self.drug_names.items():
                self.drug_aliases.setdefault(_key(name), cid)
        for cid in self.drug_names:
            self.drug_aliases.setdefault(f"cid{cid}", cid)
        if not self.se_index:
            for sid, name in self.se_names.items():
                self.se_index.setdefault(_key(name), []).append(sid)
        if not self.gene_index:
            for g, sym in self.gene_symbols.items():
                self.gene_index.setdefault(sym.upper(), g)

    # ---- loading -------------------------------------------------------------------------------
    @classmethod
    def load(cls, processed: Path) -> DDIGraph:
        drug_names: dict[int, str] = {}
        aliases: dict[str, int] = {}
        with open(processed / "drugs.csv", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                cid = int(row["cid"])
                drug_names[cid] = row["name"]
                aliases.setdefault(_key(row["name"]), cid)
        with open(processed / "drugs.csv", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):  # aliases second, so a display name always wins
                for alias in filter(None, (row.get("aliases") or "").split("|")):
                    aliases.setdefault(_key(alias), int(row["cid"]))
        with open(processed / "side_effects.csv", newline="", encoding="utf-8") as f:
            se_names = {int(r["se"]): r["name"] for r in csv.DictReader(f)}
        with open(processed / "genes.csv", newline="", encoding="utf-8") as f:
            gene_symbols = {int(r["gene"]): r["symbol"] for r in csv.DictReader(f)}

        combo = pq.read_table(processed / "combo.parquet")
        a = combo["cid_a"].to_numpy().astype(np.int64)
        b = combo["cid_b"].to_numpy().astype(np.int64)
        s = combo["se"].to_numpy()
        key = a * 100_000_000 + b
        order = np.lexsort((s, key))
        key, s = key[order], s[order]
        uniq, start = np.unique(key, return_index=True)
        ends = np.append(start[1:], len(key))
        pair_se = {(int(k // 100_000_000), int(k % 100_000_000)): np.unique(s[i:j])
                   for k, i, j in zip(uniq, start, ends, strict=True)}

        tg = pq.read_table(processed / "targets.parquet").to_pydict()
        targets: dict[int, set[int]] = {}
        for c, g in zip(tg["cid"], tg["gene"], strict=True):
            targets.setdefault(c, set()).add(g)
        pp = pq.read_table(processed / "ppi.parquet").to_pydict()
        ppi: dict[int, set[int]] = {}
        for g1, g2 in zip(pp["g1"], pp["g2"], strict=True):
            if g1 != g2:
                ppi.setdefault(g1, set()).add(g2)
                ppi.setdefault(g2, set()).add(g1)
        return cls(drug_names, se_names, gene_symbols, pair_se,
                   {k: frozenset(v) for k, v in targets.items()},
                   {k: frozenset(v) for k, v in ppi.items()}, drug_aliases=aliases)

    # ---- name resolution -----------------------------------------------------------------------
    def resolve_drug(self, name: str) -> int:
        k = _key(name)
        if k in self.drug_aliases:
            return self.drug_aliases[k]
        close = difflib.get_close_matches(k, self.drug_aliases.keys(), n=3, cutoff=0.85)
        if len(close) == 1 or (close and difflib.SequenceMatcher(None, k, close[0]).ratio() >= 0.92):
            return self.drug_aliases[close[0]]  # a typo such as "warfarine"
        raise UnknownEntity("drug", name, [self.drug_names[self.drug_aliases[c]] for c in close])

    def resolve_side_effect(self, name: str) -> list[int]:
        k = _key(name)
        if k in self.se_index:
            return self.se_index[k]
        close = difflib.get_close_matches(k, self.se_index.keys(), n=3, cutoff=0.8)
        if close and difflib.SequenceMatcher(None, k, close[0]).ratio() >= 0.9:
            return self.se_index[close[0]]
        raise UnknownEntity("side effect", name, [self.se_names[self.se_index[c][0]] for c in close])

    def resolve_gene(self, symbol: str) -> int:
        g = self.gene_index.get(symbol.strip().upper())
        if g is None:
            raise UnknownEntity("protein", symbol, [])
        return g

    # ---- facts ---------------------------------------------------------------------------------
    @staticmethod
    def _pair(a: int, b: int) -> tuple[int, int]:
        return (a, b) if a <= b else (b, a)

    def side_effects(self, a: int, b: int) -> np.ndarray:
        return self.pair_se.get(self._pair(a, b), np.zeros(0, dtype=np.int16))

    def has_side_effect(self, a: int, b: int, se_ids: list[int]) -> bool:
        return bool(np.isin(np.asarray(se_ids), self.side_effects(a, b)).any())

    def se_frequency(self, sid: int) -> float:
        """Share of all recorded pairs that have this side effect."""
        if not self._se_pairs:
            counts = np.bincount(np.concatenate(list(self.pair_se.values())).astype(np.int64))
            self._se_pairs.update({i: int(n) for i, n in enumerate(counts) if n})
        return self._se_pairs.get(int(sid), 0) / max(1, len(self.pair_se))

    def distinctive(self, a: int, b: int, n: int = 12) -> list[int]:
        """The pair's side effects, rarest across all pairs first (ties by name)."""
        ses = [int(x) for x in self.side_effects(a, b)]
        return sorted(ses, key=lambda s: (self.se_frequency(s), self.se(s).lower()))[:n]

    def is_target(self, drug: int, gene: int) -> bool:
        return gene in self.targets.get(drug, frozenset())

    def interacts(self, g1: int, g2: int) -> bool:
        return g2 in self.ppi.get(g1, frozenset())

    # ---- paths ---------------------------------------------------------------------------------
    def shortest_protein_path(self, a: int, b: int, max_genes: int = 6) -> list[int] | None:
        """Shortest chain  drug a -> target -> (interacting proteins) -> target <- drug b,  as the
        list of gene ids in between. BFS over the interactome from all of a's targets at once, with
        neighbours visited in sorted order so the returned path is deterministic. None if either
        drug has no known target or nothing connects within `max_genes` proteins."""
        src, dst = self.targets.get(a, frozenset()), self.targets.get(b, frozenset())
        if not src or not dst:
            return None
        parent: dict[int, int | None] = {g: None for g in sorted(src)}
        q = deque((g, 1) for g in sorted(src))
        while q:
            g, depth = q.popleft()
            if g in dst:
                path = [g]
                while parent[path[-1]] is not None:
                    path.append(parent[path[-1]])  # type: ignore[arg-type]
                return path[::-1]
            if depth >= max_genes:
                continue
            for n in sorted(self.ppi.get(g, ())):
                if n not in parent:
                    parent[n] = g
                    q.append((n, depth + 1))
        return None

    def path_is_valid(self, a: int, b: int, genes: list[int]) -> bool:
        if not genes or not self.is_target(a, genes[0]) or not self.is_target(b, genes[-1]):
            return False
        return all(self.interacts(x, y) for x, y in zip(genes, genes[1:], strict=False))

    # ---- presentation helpers ------------------------------------------------------------------
    def drug(self, cid: int) -> str:
        return self.drug_names.get(cid, f"CID{cid}")

    def gene(self, g: int) -> str:
        return self.gene_symbols.get(g, f"GeneID:{g}")

    def se(self, sid: int) -> str:
        return self.se_names.get(sid, str(sid))
