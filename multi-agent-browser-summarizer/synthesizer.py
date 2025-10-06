"""
Agent B: Synthesis of summaries from fetched page contents.

This module provides a simple extractive summarizer based on sentence scoring.
For a production system you could swap this out for an LLM-backed summarizer.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from typing import Iterable, List, Optional

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False


@dataclass
class Document:
    title: str
    url: str
    text: str


class Synthesizer:
    def __init__(
        self, 
        max_sentences: int = 6, 
        use_deepseek: bool = False,
        deepseek_api_key: Optional[str] = None,
        deepseek_model: str = "deepseek-chat"
    ) -> None:
        self.max_sentences = max_sentences
        self.use_deepseek = use_deepseek
        self.deepseek_api_key = deepseek_api_key or os.getenv("DEEPSEEK_API_KEY")
        self.deepseek_model = deepseek_model
        
        if self.use_deepseek and not OPENAI_AVAILABLE:
            raise ImportError("openai package is required for DeepSeek. Install with: pip install openai")
        
        if self.use_deepseek and not self.deepseek_api_key:
            raise ValueError("DeepSeek API key is required. Set DEEPSEEK_API_KEY environment variable or pass deepseek_api_key parameter")

    def summarize_documents(self, documents: Iterable[Document]) -> str:
        if self.use_deepseek:
            return self._summarize_with_deepseek(documents)
        
        # 既存の抽出型ロジック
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

    def _summarize_with_deepseek(self, documents: Iterable[Document]) -> str:
        # ドキュメントを結合（長すぎる場合は切り詰め）
        combined_text = ""
        for doc in documents:
            combined_text += f"\n\n[{doc.title}]\n{doc.text}"
        
        # 長さ制限（DeepSeek のコンテキスト長を考慮）
        if len(combined_text) > 30000:
            combined_text = combined_text[:30000] + "..."
        
        client = OpenAI(
            api_key=self.deepseek_api_key,
            base_url="https://api.deepseek.com"
        )
        
        prompt = f"""以下の複数のウェブページの内容を、{self.max_sentences}文程度で要約してください。
重要なポイントを簡潔にまとめ、日本語で回答してください。

{combined_text}"""
        
        try:
            response = client.chat.completions.create(
                model=self.deepseek_model,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=1000
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            # DeepSeek API エラーの場合は抽出型にフォールバック
            print(f"DeepSeek API error: {e}, falling back to extractive summarization")
            return self._fallback_summarize(documents)

    def _fallback_summarize(self, documents: Iterable[Document]) -> str:
        """DeepSeek API エラー時のフォールバック"""
        sentences: List[str] = []
        for doc in documents:
            sentences.extend(self._split_sentences(doc.text))

        if not sentences:
            return ""

        scores = self._score_sentences(sentences)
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

