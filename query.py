#!/usr/bin/env python3
"""
Search Australian tax legislation by semantic meaning.

Usage:
    python query.py "what are the rules for claiming home office deductions?"
    python query.py --top-k 10 "GST registration threshold"
    python query.py --full-text "instant asset write-off for small business"
"""

import argparse
import json
import sys
from pathlib import Path


INDEX_DIR = Path(__file__).parent / "index"
DATA_DIR = Path(__file__).parent / "data"
MODEL_NAME = "BAAI/bge-small-en-v1.5"


def load_index_and_chunks():
    try:
        import faiss
    except ImportError:
        sys.exit("faiss-cpu required.\nInstall: pip install faiss-cpu")

    index_path = INDEX_DIR / "faiss.index"
    chunks_path = DATA_DIR / "chunks.jsonl"

    if not index_path.exists():
        sys.exit(
            f"Index not found at {index_path}.\n"
            "Rebuild via the notebooks in notebooks/, or download from "
            "the Hugging Face dataset linked in the README."
        )
    if not chunks_path.exists():
        sys.exit(f"Chunks file not found at {chunks_path}.")

    index = faiss.read_index(str(index_path))
    with open(chunks_path) as f:
        chunks = [json.loads(line) for line in f]
    return index, chunks


def search(question, top_k=5):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        sys.exit(
            "sentence-transformers required.\n"
            "Install: pip install sentence-transformers"
        )

    index, chunks = load_index_and_chunks()
    model = SentenceTransformer(MODEL_NAME)

    query_emb = model.encode(
        [question], normalize_embeddings=True, convert_to_numpy=True
    )
    scores, indices = index.search(query_emb, top_k)

    results = []
    for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), 1):
        chunk = chunks[idx]
        results.append({
            "rank": rank,
            "score": float(score),
            "citation": chunk["doc_citation"],
            "doc_type": chunk["doc_type"],
            "url": chunk["doc_url"],
            "text": chunk["text"],
        })
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Search Australian tax legislation by semantic meaning.",
    )
    parser.add_argument(
        "question",
        nargs="+",
        help="The question. Quote it: python query.py 'home office deduction rules'",
    )
    parser.add_argument(
        "--top-k", type=int, default=5,
        help="Number of results to return (default: 5)",
    )
    parser.add_argument(
        "--full-text", action="store_true",
        help="Show the full chunk text instead of a 300-character preview",
    )
    args = parser.parse_args()

    question = " ".join(args.question)
    results = search(question, top_k=args.top_k)

    print(f"\nQuery: {question}")
    print(f"Top {len(results)} results:\n")

    for r in results:
        print(f"[{r['rank']}] score={r['score']:.3f}  ({r['doc_type']})")
        print(f"    {r['citation']}")
        preview = r["text"] if args.full_text else r["text"][:300].replace("\n", " ")
        suffix = "" if args.full_text else "..."
        print(f"    {preview}{suffix}")
        print(f"    {r['url']}")
        print()


if __name__ == "__main__":
    main()
