"""Find MIN_SIM: print top-1 cosine similarity for in-scope vs out-of-scope questions.

Usage:
  python -m scripts.calibrate path/to/Sound.pdf
"""
import sys
import numpy as np
from app import extract, chunker, llm

if len(sys.argv) < 2:
    print("Usage: python -m scripts.calibrate path/to/Sound.pdf")
    sys.exit(1)

pages = extract.extract_pages(sys.argv[1])
chunks = chunker.chunk_pages(pages)
vecs = np.vstack(
    [
        llm.embed([c["text"] for c in chunks[i : i + 16]], mode="document")
        for i in range(0, len(chunks), 16)
    ]
)

IN = [
    "How is sound produced?",
    "What is frequency?",
    "Why can't sound travel in vacuum?",
    "What is an echo?",
    "What are ultrasound uses?",
]
OUT = [
    "Who won the cricket world cup?",
    "How do I bake a cake?",
    "What is the capital of France?",
    "Explain photosynthesis",
    "Write a python loop",
]


def top(q: str) -> float:
    return float((vecs @ llm.embed([q], mode="query")[0]).max())


in_scores = [top(q) for q in IN]
out_scores = [top(q) for q in OUT]

print(f"Extracted {len(pages)} pages -> {len(chunks)} chunks")
print("in-scope  :", [round(x, 3) for x in in_scores])
print("out-scope :", [round(x, 3) for x in out_scores])
print("suggested MIN_SIM ~", round((min(in_scores) + max(out_scores)) / 2, 3))
if min(in_scores) <= max(out_scores):
    print("WARNING: min(in) <= max(out). Revisit extraction, chunking, or embedding model.")
