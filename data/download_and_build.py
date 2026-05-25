"""
One script: downloads real PubMedQA data and builds FAISS+BM25 index.
Run from repo root: python data/download_and_build.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from medrag_te.kb_builder import build_knowledge_base

if __name__ == "__main__":
    build_knowledge_base(out_dir="data/processed", n_corpus=5000, seed=42)
