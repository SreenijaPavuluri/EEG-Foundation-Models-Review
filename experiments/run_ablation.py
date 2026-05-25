"""
Ablation study for MedRAG-TE.
Configs: Full, -Temporal, -Evidence, -Both, and lambda sensitivity.
Usage: python experiments/run_ablation.py [--n_questions 200] [--seed 42]
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import pickle
import json
import numpy as np
import pandas as pd
from tqdm import tqdm
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

from medrag_te.te_scorer import TEScorer
from medrag_te.generator import generate_answer
from medrag_te.baselines import retrieve_medrag_te, retrieve_naive_rag
from medrag_te.evaluator import evaluate_method, print_results_table


def load_corpus(corpus_dir: str):
    with open(os.path.join(corpus_dir, "metadata.pkl"), "rb") as f:
        metadata = pickle.load(f)
    with open(os.path.join(corpus_dir, "corpus_chunks.pkl"), "rb") as f:
        corpus_chunks = pickle.load(f)
    all_embeddings = np.load(os.path.join(corpus_dir, "embeddings.npy"))
    return metadata, corpus_chunks, all_embeddings


def run_config(name, mode, lambda_decay, qa_data, q_embeddings, all_embeddings, metadata, corpus_chunks, gold_labels):
    scorer = TEScorer(lambda_decay=lambda_decay, current_year=2024)
    preds = []
    retrieved_docs_list = []

    for idx in tqdm(range(len(qa_data)), desc=name):
        question = qa_data[idx]["question"]
        q_emb = q_embeddings[idx]

        if mode == "cosine":
            docs = retrieve_naive_rag(q_emb, all_embeddings, metadata)
        else:
            docs = retrieve_medrag_te(q_emb, all_embeddings, metadata, scorer, mode=mode)

        chunks = [corpus_chunks[d["index"]] for d in docs[:3]] if docs else None
        pred = generate_answer(question, chunks)
        preds.append(pred)
        retrieved_docs_list.append(docs)

    return evaluate_method(name, preds, gold_labels, retrieved_docs_list)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_questions", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--corpus_dir", default="data/processed")
    parser.add_argument("--results_dir", default="results")
    args = parser.parse_args()

    os.makedirs(os.path.join(args.results_dir, "tables"), exist_ok=True)

    metadata, corpus_chunks, all_embeddings = load_corpus(args.corpus_dir)

    print("Loading pqa_labeled...")
    qa_data = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")
    qa_data = qa_data.shuffle(seed=args.seed).select(range(args.n_questions))
    gold_labels = [item["final_decision"] for item in qa_data]

    embedder = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    questions = [item["question"] for item in qa_data]
    q_embeddings = embedder.encode(questions, batch_size=32, normalize_embeddings=True)

    # Main ablation configs
    ablation_configs = [
        ("Full MedRAG-TE (λ=0.1)",   "te",            0.1),
        ("-Temporal",                 "te_notemporal", 0.1),
        ("-Evidence",                 "te_noevidence", 0.1),
        ("-Both (=NaiveRAG)",         "cosine",        0.1),
    ]

    # Lambda sensitivity configs
    lambda_configs = [
        ("λ=0.05", "te", 0.05),
        ("λ=0.10", "te", 0.10),
        ("λ=0.20", "te", 0.20),
    ]

    print("\n=== ABLATION STUDY ===")
    ablation_results = []
    for name, mode, lam in ablation_configs:
        r = run_config(name, mode, lam, qa_data, q_embeddings, all_embeddings, metadata, corpus_chunks, gold_labels)
        ablation_results.append(r)
        print(f"{name}: Acc={r['Accuracy']:.4f}, TCS={r['TCS']:.4f}, EQS={r['EQS']:.4f}")

    print("\n=== LAMBDA SENSITIVITY ===")
    lambda_results = []
    for name, mode, lam in lambda_configs:
        r = run_config(name, mode, lam, qa_data, q_embeddings, all_embeddings, metadata, corpus_chunks, gold_labels)
        lambda_results.append(r)
        print(f"{name}: Acc={r['Accuracy']:.4f}, TCS={r['TCS']:.4f}, EQS={r['EQS']:.4f}")

    best = max(lambda_results, key=lambda x: x["Accuracy"])
    print(f"\nBest lambda by accuracy: {best['Method']} (Acc={best['Accuracy']:.4f})")

    all_results = ablation_results + lambda_results
    df = pd.DataFrame(all_results)
    df.to_csv(os.path.join(args.results_dir, "tables", "ablation_results.csv"), index=False)
    print(f"\nSaved to {args.results_dir}/tables/ablation_results.csv")
    print_results_table(all_results)


if __name__ == "__main__":
    main()
