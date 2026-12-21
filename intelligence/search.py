"""Case-scoped page passages, keyword cosine, MiniLM cosine and rank fusion."""
import re
from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock

import numpy as np

from .embeddings import embed
from .normalization import tokens
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass(frozen=True)
class Passage:
    document_id: str
    name: str
    page: int
    text: str
    search_text: str
    evidence: tuple
    context: str | None = None


def page_lines(page):
    sections = {}
    for word in page.get("words", []):
        sections.setdefault(tuple(word["line"]), []).append(word["text"])
    return [" ".join(words) for words in sections.values()]


def passages(documents, corrections=None, flags=None):
    corrections = corrections or {}
    flags = flags or set()
    result = []
    for key, name, pages in documents:
        for page in pages:
            lines = [line for line in page_lines(page) if line.strip()]
            for start in range(0, len(lines), 5):
                excerpt = " ".join(lines[start:start + 6])
                observations = [field for field in page["fields"] if field["source_line"].split("\n")[0] in excerpt]
                reviewed = [corrections[field["id"]] for field in observations if field["id"] in corrections]
                text = excerpt + (" Revised reading: " + " ".join(reviewed) if reviewed else "")
                context = "Possible recorded-owner conflict in this case." if key in flags and any(
                    field["field"] == "owner" for field in observations) else None
                if context:
                    text += " " + context + " Conflicting ownership details."
                result.append(Passage(key, name, page["page"], excerpt, text,
                                      tuple((field["id"], corrections.get(field["id"], field["original"]))
                                            for field in observations), context))
    return result


def search_tokens(text):
    return tokens(re.sub(r"(?<=\d)\s*/\s*(?=\d)", "/", text))


def ranking(scores, minimum=None):
    order = np.argsort(-scores, kind="stable").tolist()
    return order if minimum is None else [point for point in order if scores[point] > minimum]


class SearchIndex:
    def __init__(self, entries):
        self.entries = entries
        self.by_page = {}
        for entry in entries:
            self.by_page.setdefault((entry.document_id, entry.page), []).append(entry)
        texts = [entry.search_text for entry in entries]
        self.vectorizer = TfidfVectorizer(tokenizer=search_tokens, token_pattern=None, ngram_range=(1, 2),
                                          sublinear_tf=True)
        self.keyword = self.vectorizer.fit_transform(texts) if any(map(search_tokens, texts)) else None
        self.semantic = embed(texts)

    def query(self, query, method, limit=10, query_vector=None):
        if not self.entries:
            return []
        word_scores = np.zeros(len(self.entries))
        if method != "semantic" and self.keyword is not None:
            word_scores = (self.keyword @ self.vectorizer.transform([query]).T).toarray().ravel()
        semantic_scores = np.zeros(len(self.entries))
        if method != "keyword":
            embedding = embed([query])[0] if query_vector is None else query_vector
            semantic_scores = self.semantic @ embedding
        if method == "keyword":
            order, values = ranking(word_scores, 0), word_scores
        elif method == "semantic":
            order, values = ranking(semantic_scores), semantic_scores
        else:
            values = np.zeros(len(self.entries))
            for scores, minimum in ((word_scores, 0), (semantic_scores, None)):
                for rank, index in enumerate(ranking(scores, minimum), 1):
                    values[index] += 1 / (12 + rank)
            order = ranking(values)
        results, seen = [], set()
        words = set(search_tokens(query))
        for index in order:
            hit = self.entries[index]
            key = (hit.document_id, hit.page)
            if key not in seen:
                seen.add(key)
                # Keep the rank of the highest-scoring passage and show a literal
                # source excerpt when another passage on that page has more query terms.
                overlap = lambda entry: len(words.intersection(search_tokens(entry.search_text)))
                literal = max(self.by_page[key], key=overlap)
                if overlap(literal) > overlap(hit):
                    hit = literal
                anchor = max(((len(words.intersection(search_tokens(value))), field)
                              for field, value in hit.evidence), default=(0, None))
                results.append({"document_id": hit.document_id, "name": hit.name, "page": hit.page,
                                "excerpt": hit.text, "score": float(values[index]),
                                "field_id": anchor[1] if anchor[0] else None, "context": hit.context})
            if len(results) == limit:
                break
        return results


_CACHE = OrderedDict()
_CACHE_LOCK = Lock()


def case_index(key, documents, corrections, flags):
    with _CACHE_LOCK:
        if key in _CACHE:
            _CACHE.move_to_end(key)
            return _CACHE[key]
    index = SearchIndex(passages(documents, corrections, flags))
    with _CACHE_LOCK:
        _CACHE[key] = index
        if len(_CACHE) > 4:
            _CACHE.popitem(last=False)
    return index

