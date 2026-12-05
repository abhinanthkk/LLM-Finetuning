"""Retrieval over the OGMP chunks (bge-small embeddings) and the RAG prompt format used for training and the app."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EMBED = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
REFUSAL = "The retrieved guidance excerpts do not contain the answer to this question."
SYSTEM = ("You are an assistant for oil and gas engineers. Answer questions about methane emissions using only the "
          "OGMP (Oil & Gas Methane Partnership) technical guidance excerpts provided. If the excerpts do not contain "
          f"the answer, say: \"{REFUSAL}\"")

CHUNKS = {c["id"]: c for c in map(json.loads, open(ROOT / "data/chunks.jsonl", encoding="utf-8"))}
IDS = list(CHUNKS)
_model, _E, _tf, _X = None, None, None, None


def _emb():
    global _model, _E
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(EMBED, device="cuda")
        docs = [f"{CHUNKS[i]['doc']} {CHUNKS[i]['section']}\n{CHUNKS[i]['text']}" for i in IDS]
        _E = _model.encode(docs, normalize_embeddings=True, batch_size=32)
        from sklearn.feature_extraction.text import TfidfVectorizer
        global _tf, _X
        _tf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english").fit(docs)
        _X = _tf.transform(docs)
    return _model, _E


def scores(questions):
    """Hybrid relevance (questions x chunks): dense cosine + 0.5 x TF-IDF cosine. Recall of the right chunk at 2: 83%
    (dense alone 69%, TF-IDF alone 78%) on the test questions."""
    m, E = _emb()
    Q = m.encode([QUERY_PREFIX + q for q in questions], normalize_embeddings=True, batch_size=64)
    return Q @ E.T + 0.5 * (_tf.transform(questions) @ _X.T).toarray()


def retrieve(questions, k=2, exclude=None):
    """Top-k chunk ids per question (best first); exclude[i] is a chunk id to leave out for question i."""
    S = scores(questions)
    out = []
    for i, row in enumerate(S):
        ids = [IDS[j] for j in np.argsort(-row)]
        out.append([c for c in ids if not exclude or c != exclude[i]][:k])
    return out


def user_message(question, chunk_ids):
    """The user turn: numbered excerpts, then the question."""
    ex = "\n\n".join(f"[{n}] ({CHUNKS[c]['doc']}, {CHUNKS[c]['section']})\n{CHUNKS[c]['text']}" for n, c in enumerate(chunk_ids, 1))
    return f"Guidance excerpts:\n{ex}\n\nQuestion: {question}"


def prompt(question, chunk_ids):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_message(question, chunk_ids)}]
