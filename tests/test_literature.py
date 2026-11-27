import json
import re
import zlib

import numpy as np
import pytest
from biomedrag import models

from bioagent.literature import Literature, load_scifact_corpus


class FakeEncoder:
    def encode(self, texts, batch_size=64):
        out = np.zeros((len(texts), 32), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z]+", t.lower()):
                out[i, zlib.crc32(w.encode()) % 32] += 1
        return out


class FakeScorer:
    def predict(self, pairs, batch_size=64):
        return np.array([len(set(q.lower().split()) & set(p.lower().split())) for q, p in pairs], dtype=float)


@pytest.fixture(autouse=True)
def fake_models(monkeypatch):
    encoder = FakeEncoder()
    monkeypatch.setattr(models, "load_encoder", lambda name: encoder)
    monkeypatch.setattr(models, "load_cross_encoder", lambda name: FakeScorer())


def corpus(tmp_path):
    (tmp_path / "data").mkdir()
    rows = [{"doc_id": 1, "title": "Aspirin and cancer", "abstract": ["Aspirin reduced ", "colorectal cancer."]},
            {"doc_id": 2, "title": "Statins", "abstract": ["Statins lowered LDL."]},
            {"doc_id": 3, "title": "Vitamin D", "abstract": ["Vitamin D and falls."]}]
    (tmp_path / "data" / "corpus.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return load_scifact_corpus(tmp_path)


def test_corpus_joins_sentences_and_keeps_ids_as_strings(tmp_path):
    docs = corpus(tmp_path)
    assert docs[0].id == "1" and docs[0].text == "Aspirin reduced colorectal cancer."


def test_search_and_embedding_cache(tmp_path):
    docs = corpus(tmp_path)
    cache = tmp_path / "emb.npy"
    lit = Literature(docs, cache=cache)
    assert lit.search("aspirin colorectal cancer", k=1)[0].doc_id == "1"
    assert cache.exists()
    np.save(cache, np.load(cache)[:2])  # stale cache (wrong size) is ignored and rebuilt
    lit2 = Literature(docs, cache=cache)
    assert np.load(cache).shape[0] == 3 and lit2.get("2").title == "Statins"
