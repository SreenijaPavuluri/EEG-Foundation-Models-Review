"""
Case study generator for MedRAG-TE qualitative analysis.
Finds examples where MedRAG-TE wins, both correct, and MedRAG-TE fails.
Usage: python experiments/run_case_study.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pickle
import json
import numpy as np
import pandas as pd
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

from medrag_te.te_scorer import TEScorer
from medrag_te.generator import generate_answer
from medrag_te.baselines import retrieve_naive_rag, retrieve_medrag_te


def load_corpus(corpus_dir: str = "data/processed"):
    with open(os.path.join(corpus_dir, "metadata.pkl"), "rb") as f:
        metadata = pickle.load(f)
    with open(os.path.join(corpus_dir, "corpus_chunks.pkl"), "rb") as f:
        corpus_chunks = pickle.load(f)
    all_embeddings = np.load(os.path.join(corpus_dir, "embeddings.npy"))
    return metadata, corpus_chunks, all_embeddings


def format_docs(docs, corpus_chunks, scorer):
    lines = []
    for rank, d in enumerate(docs[:3], 1):
        meta = d["metadata"]
        scores = d["scores"]
        lines.append(f"  [{rank}] {scorer.explain(meta, scores)}")
        text_preview = corpus_chunks[d["index"]][:200].replace("\n", " ")
        lines.append(f"      Text: {text_preview}...")
    return "\n".join(lines)


def main():
    os.makedirs("results/tables", exist_ok=True)

    metadata, corpus_chunks, all_embeddings = load_corpus()

    print("Loading 200 questions...")
    qa_data = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")
    qa_data = qa_data.shuffle(seed=42).select(range(200))

    embedder = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    questions = [item["question"] for item in qa_data]
    q_embeddings = embedder.encode(questions, batch_size=32, normalize_embeddings=True)

    scorer = TEScorer(lambda_decay=0.1, current_year=2024)

    results = []
    for idx in range(200):
        item = qa_data[idx]
        question = item["question"]
        gold = item["final_decision"]
        q_emb = q_embeddings[idx]

        naive_docs = retrieve_naive_rag(q_emb, all_embeddings, metadata)
        te_docs = retrieve_medrag_te(q_emb, all_embeddings, metadata, scorer)

        naive_chunks = [corpus_chunks[d["index"]] for d in naive_docs[:3]]
        te_chunks = [corpus_chunks[d["index"]] for d in te_docs[:3]]

        naive_pred = generate_answer(question, naive_chunks)
        te_pred = generate_answer(question, te_chunks)

        results.append({
            "idx": idx,
            "question": question,
            "gold": gold,
            "naive_pred": naive_pred,
            "te_pred": te_pred,
            "naive_correct": naive_pred == gold,
            "te_correct": te_pred == gold,
            "naive_docs": naive_docs,
            "te_docs": te_docs,
        })

    # Find cases
    case1 = next((r for r in results if r["te_correct"] and not r["naive_correct"]), None)
    case2 = next((r for r in results if r["te_correct"] and r["naive_correct"]), None)
    case3 = next((r for r in results if not r["te_correct"]), None)

    lines = []
    lines.append("=" * 70)
    lines.append("CASE STUDIES — MedRAG-TE vs NaiveRAG on Real PubMedQA")
    lines.append("=" * 70)

    if case1:
        lines.append("\n\nCASE 1: MedRAG-TE CORRECT, NaiveRAG WRONG")
        lines.append(f"Question: {case1['question']}")
        lines.append(f"Gold Answer: {case1['gold']}")
        lines.append(f"NaiveRAG Prediction: {case1['naive_pred']}")
        lines.append(f"MedRAG-TE Prediction: {case1['te_pred']}")
        lines.append("\nNaiveRAG top-3 retrieved docs:")
        lines.append(format_docs(case1["naive_docs"], corpus_chunks, scorer))
        lines.append("\nMedRAG-TE top-3 retrieved docs:")
        lines.append(format_docs(case1["te_docs"], corpus_chunks, scorer))
        naive_years = [d["metadata"]["pub_year"] for d in case1["naive_docs"][:3]]
        te_years = [d["metadata"]["pub_year"] for d in case1["te_docs"][:3]]
        lines.append(f"\nAnalysis: NaiveRAG retrieved articles from years {naive_years}. "
                     f"MedRAG-TE retrieved more recent articles from {te_years}, "
                     f"leading to the correct answer.")
    else:
        lines.append("\nCASE 1: No case found where TE correct and Naive wrong.")

    if case2:
        lines.append("\n\nCASE 2: BOTH CORRECT (Explainability Demonstration)")
        lines.append(f"Question: {case2['question']}")
        lines.append(f"Gold Answer: {case2['gold']}")
        lines.append(f"NaiveRAG Prediction: {case2['naive_pred']}")
        lines.append(f"MedRAG-TE Prediction: {case2['te_pred']}")
        lines.append("\nMedRAG-TE top-3 retrieved docs with full explanation:")
        lines.append(format_docs(case2["te_docs"], corpus_chunks, scorer))
        lines.append("\nThis demonstrates the explainability feature: each retrieved document")
        lines.append("is tagged with its real PMID, publication year, evidence type,")
        lines.append("temporal weight, evidence weight, and final composite score.")
    else:
        lines.append("\nCASE 2: No case found where both correct.")

    if case3:
        lines.append("\n\nCASE 3: MedRAG-TE WRONG (Failure Analysis)")
        lines.append(f"Question: {case3['question']}")
        lines.append(f"Gold Answer: {case3['gold']}")
        lines.append(f"NaiveRAG Prediction: {case3['naive_pred']}")
        lines.append(f"MedRAG-TE Prediction: {case3['te_pred']}")
        lines.append("\nMedRAG-TE top-3 retrieved docs:")
        lines.append(format_docs(case3["te_docs"], corpus_chunks, scorer))
        lines.append("\nFailure Analysis: The temporal and evidence weighting may over-prioritize")
        lines.append("recent high-quality studies, potentially missing established findings")
        lines.append("from older but relevant literature. The flan-t5-small generator's")
        lines.append("limited capacity may also contribute to parsing errors.")
    else:
        lines.append("\nCASE 3: No failure case found in 200 questions.")

    lines.append("\n" + "=" * 70)
    # Summary stats
    n_te_win = sum(1 for r in results if r["te_correct"] and not r["naive_correct"])
    n_naive_win = sum(1 for r in results if r["naive_correct"] and not r["te_correct"])
    n_both = sum(1 for r in results if r["te_correct"] and r["naive_correct"])
    n_neither = sum(1 for r in results if not r["te_correct"] and not r["naive_correct"])
    lines.append(f"\nSummary over 200 questions:")
    lines.append(f"  MedRAG-TE wins: {n_te_win}")
    lines.append(f"  NaiveRAG wins: {n_naive_win}")
    lines.append(f"  Both correct: {n_both}")
    lines.append(f"  Neither correct: {n_neither}")
    lines.append("\nAll cases drawn from real PubMedQA pqa_labeled (seed=42)")

    output = "\n".join(lines)
    print(output)

    with open("results/tables/case_studies.txt", "w") as f:
        f.write(output)
    print("\nSaved to results/tables/case_studies.txt")


if __name__ == "__main__":
    main()
