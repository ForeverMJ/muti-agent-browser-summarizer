"""
Orchestrator: Coordinates Searcher and Synthesizer.

CLI usage:
    python -m multi-agent-browser-summarizer.orchestrator \
        --urls https://example.com https://www.python.org \
        --max-sentences 6 \
        --out result.md \
        --use-deepseek
"""

from __future__ import annotations

import argparse
import pathlib
from typing import List

from .searcher import Searcher, PageContent
from .synthesizer import Synthesizer, Document


def run(urls: List[str], max_sentences: int, out_path: str, use_deepseek: bool = False) -> str:
    searcher = Searcher()
    pages: List[PageContent] = searcher.fetch_many(urls)

    docs = [Document(title=p.title, url=p.url, text=p.text) for p in pages]
    synthesizer = Synthesizer(max_sentences=max_sentences, use_deepseek=use_deepseek)
    summary = synthesizer.summarize_documents(docs)

    header_lines = [
        "# Summary",
        "",
        "## Sources",
        *[f"- [{p.title}]({p.url})" for p in pages],
        "",
        "## Summary",
        summary or "(no content)",
        "",
    ]
    output_text = "\n".join(header_lines)

    path = pathlib.Path(out_path)
    path.write_text(output_text, encoding="utf-8")
    return str(path.resolve())


def main() -> None:
    parser = argparse.ArgumentParser(description="Coordinate web fetching and summarization")
    parser.add_argument("--urls", nargs="+", help="List of URLs to fetch", required=True)
    parser.add_argument("--max-sentences", type=int, default=6)
    parser.add_argument("--out", type=str, default="result.md")
    parser.add_argument("--use-deepseek", action="store_true", help="Use DeepSeek API for summarization")
    args = parser.parse_args()

    output = run(args.urls, args.max_sentences, args.out, args.use_deepseek)
    print(f"Wrote summary to: {output}")


if __name__ == "__main__":
    main()

