import re
import numpy as np
from collections import Counter, defaultdict
from typing import Dict, List


# Function words, plus the words users put around a request ("Find video of ...").
STOPWORDS = frozenset(
    "a an and are as at be by for from has have he her his in into is it its of on or "
    "she that the their there they this to was were while who with "
    "find show me video clip scene image frame".split()
)


def tokenize(text: str) -> List[str]:
    """Lowercase word tokens without stopwords (works for non-English text too)"""
    return [t for t in re.findall(r"\w+", text.lower()) if t not in STOPWORDS]


class BM25Index:
    """
    BM25 keyword search over captions.
    Complements the SBERT embeddings on exact terms (objects, colors, on-screen text).
    """

    def __init__(self, documents: List[str], k1: float = 1.5, b: float = 0.75):
        self.num_docs = len(documents)
        doc_tokens = [tokenize(d) for d in documents]
        lengths = np.array([len(t) for t in doc_tokens], dtype=np.float32)
        avg_length = max(float(lengths.mean()), 1.0) if self.num_docs else 1.0

        postings = defaultdict(list)
        for doc_id, tokens in enumerate(doc_tokens):
            for term, tf in Counter(tokens).items():
                postings[term].append((doc_id, tf))

        # term -> (document ids, precomputed BM25 contribution of the term)
        self.postings: Dict[str, tuple] = {}
        for term, entries in postings.items():
            ids = np.array([e[0] for e in entries], dtype=np.int64)
            tf = np.array([e[1] for e in entries], dtype=np.float32)
            idf = np.log(1 + (self.num_docs - len(ids) + 0.5) / (len(ids) + 0.5))
            norm = k1 * (1 - b + b * lengths[ids] / avg_length)
            self.postings[term] = (ids, idf * tf * (k1 + 1) / (tf + norm))

    def score(self, query: str) -> np.ndarray:
        """BM25 score of every document for the query"""
        scores = np.zeros(self.num_docs, dtype=np.float32)
        for term in set(tokenize(query)):
            if term in self.postings:
                ids, weights = self.postings[term]
                scores[ids] += weights
        return scores
