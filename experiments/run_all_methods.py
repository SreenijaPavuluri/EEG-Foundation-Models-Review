"""
Run all 5 retrieval methods on 200 real PubMedQA questions.
Usage: python experiments/run_all_methods.py [--n_questions 200] [--seed 42] [--lambda_decay 0.1]
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import pickle
import json
import csv
import numpy as np
import pandas as pd
from tqdm import tqdm
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

from medrag_te.te_scorer import TEScorer
from medrag_te.generator import generate_answer
from medrag_te.baselines import (
    retrieve_norag, retrieve_naive_rag, retrieve_bm25,
    retrieve_hybrid, retrieve_medrag_te,
)
from medrag_te.evaluator import evaluate_method, print_results_table, run_sanity_checks


def load_corpus(corpus_dir: str):
    with open(os.path.join(corpus_dir, "metadata.pkl"), "rb") as f:
        metadata = pickle.load(f)
    with open(os.path.join(corpus_dir, "corpus_chunks.pkl"), "rb") as f:
        corpus_chunks = pickle.load(f)
    with open(os.path.join(corpus_dir, "bm25_index.pkl"), "rb") as f:
        bm25 = pickle.load(f)
    all_embeddings = np.load(os.path.join(corpus_dir, "embeddings.npy"))
    assert len(metadata) == 5000, f"Expected 5000 chunks, got {len(metadata)}"
    print(f"Loaded corpus: {len(metadata)} real PubMed chunks")
    return metadata, corpus_chunks, bm25, all_embeddings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_questions", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lambda_decay", type=float, default=0.1)
    parser.add_argument("--corpus_dir", default="data/processed")
    parser.add_argument("--results_dir", default="results")
    args = parser.parse_args()

    os.makedirs(os.path.join(args.results_dir, "tables"), exist_ok=True)
    os.makedirs(os.path.join(args.results_dir, "raw"), exist_ok=True)

    # Load corpus
    metadata, corpus_chunks, bm25, all_embeddings = load_corpus(args.corpus_dir)

    # Load QA evaluation set
    print("Loading pqa_labeled (200 questions, seed=42)...")
    qa_data = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")
    qa_data = qa_data.shuffle(seed=args.seed)
    qa_data = qa_data.select(range(args.n_questions))
    print(f"Loaded {len(qa_data)} QA pairs")

    # Embed questions
    print("Embedding questions...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    questions = [item["question"] for item in qa_data]
    gold_labels = [item["final_decision"] for item in qa_data]
    q_embeddings = embedder.encode(questions, batch_size=32, normalize_embeddings=True)

    scorer = TEScorer(lambda_decay=args.lambda_decay, current_year=2024)

    methods = {
        "NoRAG": "norag",
        "BM25RAG": "bm25",
        "NaiveRAG": "cosine",
        "HybridRAG": "hybrid",
        "MedRAG-TE": "te",
    }

    all_results = {}
    raw_rows = []

    for method_name, mode in methods.items():
        print(f"\nRunning {method_name}...")
        preds = []
        retrieved_docs_list = []

        for idx in tqdm(range(len(qa_data)), desc=method_name):
            item = qa_data[idx]
            question = item["question"]
            q_emb = q_embeddings[idx]
            q_tokens = question.lower().split()

            if mode == "norag":
                docs = retrieve_norag(question)
            elif mode == "cosine":
                docs = retrieve_naive_rag(q_emb, all_embeddings, metadata)
            elif mode == "bm25":
                docs = retrieve_bm25(q_tokens, bm25, metadata)
            elif mode == "hybrid":
                docs = retrieve_hybrid(q_emb, all_embeddings, q_tokens, bm25, metadata)
            elif mode == "te":
                docs = retrieve_medrag_te(q_emb, all_embeddings, metadata, scorer)
            else:
                docs = []

            if docs:
                chunks = [corpus_chunks[d["index"]] for d in docs[:3]]
            else:
                chunks = None

            pred = generate_answer(question, chunks)
            preds.append(pred)
            retrieved_docs_list.append(docs)

            raw_rows.append({
                "method": method_name,
                "question_idx": idx,
                "question": question,
                "gold": gold_labels[idx],
                "pred": pred,
                "correct": pred == gold_labels[idx],
            })

        result = evaluate_method(method_name, preds, gold_labels, retrieved_docs_list)
        all_results[method_name] = result

        # Save per-method retrieved docs info
        method_detail = []
        for idx, docs in enumerate(retrieved_docs_list):
            method_detail.append({
                "question_idx": idx,
                "retrieved_pmids": [d["metadata"]["pubid"] for d in docs],
                "retrieved_years": [d["metadata"]["pub_year"] for d in docs],
                "retrieved_ev_types": [d["metadata"]["evidence_type"] for d in docs],
                "retrieved_ev_weights": [d["metadata"]["evidence_weight"] for d in docs],
            })
        with open(os.path.join(args.results_dir, "raw", f"{method_name}_retrieved.json"), "w") as f:
            json.dump(method_detail, f, indent=2)

    # Results table
    results_list = list(all_results.values())
    print_results_table(results_list)
    passed = run_sanity_checks(results_list)
    if not passed:
        print("WARNING: Some sanity checks failed. Review the results.")

    df = pd.DataFrame(results_list)
    df.to_csv(os.path.join(args.results_dir, "tables", "main_results.csv"), index=False)
    print(f"\nSaved to {args.results_dir}/tables/main_results.csv")

    # Save raw predictions
    raw_df = pd.DataFrame(raw_rows)
    raw_df.to_csv(os.path.join(args.results_dir, "raw", "all_predictions.csv"), index=False)

    print("\nAll methods use REAL PubMedQA data (qiaojin/PubMedQA, pqa_labeled, seed=42)")
    return results_list


if __name__ == "__main__":
    main()
