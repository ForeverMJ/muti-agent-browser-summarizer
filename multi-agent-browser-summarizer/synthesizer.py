"""
Agent B: Synthesis of summaries from fetched page contents.

This module provides a simple extractive summarizer based on sentence scoring.
For a production system you could swap this out for an LLM-backed summarizer.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable, List


@dataclass
class Document:
    title: str
    url: str
    text: str


class Synthesizer:
    def __init__(self, max_sentences: int = 6) -> None:
        self.max_sentences = max_sentences

    def summarize_documents(self, documents: Iterable[Document]) -> str:
        sentences: List[str] = []
        for doc in documents:
            sentences.extend(self._split_sentences(doc.text))

        if not sentences:
            return ""

        scores = self._score_sentences(sentences)
        # Select top-N sentences preserving original order
        ranked_indices = sorted(range(len(sentences)), key=lambda i: scores[i], reverse=True)
        top_indices = sorted(ranked_indices[: self.max_sentences])
        selected = [sentences[i].strip() for i in top_indices]
        return "\n".join(selected)

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        # Basic sentence split; keeps punctuation
        parts = re.split(r"(?<=[。．.!?！？])\s+|\n+", text)
        return [p for p in parts if p and p.strip()]

    @staticmethod
    def _score_sentences(sentences: List[str]) -> List[float]:
        # TF scoring with log-normalized length penalty
        tokenized = [Synthesizer._tokenize(s) for s in sentences]
        term_freq: dict[str, int] = {}
        for toks in tokenized:
            for t in set(toks):
                term_freq[t] = term_freq.get(t, 0) + 1

        num_sentences = len(sentences)
        scores: List[float] = []
        for toks in tokenized:
            if not toks:
                scores.append(0.0)
                continue
            tfidf = sum(1.0 / (1.0 + math.log(1 + term_freq.get(t, 1))) for t in toks)
            length_penalty = 1.0 / (1.0 + math.log(1 + len(toks)))
            scores.append(tfidf * length_penalty)
        return scores

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        # Simple word tokenizer for multilingual text
        text = text.lower()
        text = re.sub(r"[^\w\u4e00-\u9fff]+", " ", text)
        return [t for t in text.split() if t]


__all__ = ["Synthesizer", "Document"]

