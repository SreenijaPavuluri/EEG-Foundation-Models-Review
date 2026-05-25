"""
Knowledge Base Builder for MedRAG-TE.
Downloads pqa_artificial from qiaojin/PubMedQA (HuggingFace),
builds FAISS + BM25 indices from real PubMed abstracts.
"""
import os
import pickle
import numpy as np
from collections import Counter
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
import faiss
from rank_bm25 import BM25Okapi
from tqdm import tqdm


def get_year_from_pmid(pubid: int) -> int:
    if pubid < 100000:   return 1975
    elif pubid < 500000:  return 1980
    elif pubid < 1000000: return 1985
    elif pubid < 2000000: return 1990
    elif pubid < 4000000: return 1995
    elif pubid < 7000000: return 1998
    elif pubid < 10000000: return 2000
    elif pubid < 12000000: return 2001
    elif pubid < 14000000: return 2002
    elif pubid < 16000000: return 2003
    elif pubid < 18000000: return 2004
    elif pubid < 20000000: return 2005
    elif pubid < 22000000: return 2006
    elif pubid < 24000000: return 2007
    elif pubid < 26000000: return 2008
    elif pubid < 28000000: return 2009
    elif pubid < 30000000: return 2010
    elif pubid < 32000000: return 2011
    elif pubid < 34000000: return 2012
    elif pubid < 36000000: return 2013
    elif pubid < 38000000: return 2014
    elif pubid < 40000000: return 2015
    elif pubid < 42000000: return 2016
    elif pubid < 44000000: return 2017
    elif pubid < 46000000: return 2018
    elif pubid < 48000000: return 2019
    elif pubid < 50000000: return 2020
    elif pubid < 52000000: return 2021
    elif pubid < 54000000: return 2022
    else:                  return 2023


def get_evidence_type(text: str) -> tuple:
    text_lower = text.lower()
    if any(w in text_lower for w in
           ["guideline", "recommendation", "clinical practice",
            "consensus statement", "practice parameter"]):
        return "Clinical Practice Guideline", 1.0
    elif any(w in text_lower for w in
             ["systematic review", "meta-analysis", "cochrane"]):
        return "Systematic Review", 0.95
    elif any(w in text_lower for w in
             ["randomized", "randomised", "rct", "double-blind",
              "placebo-controlled", "clinical trial"]):
        return "Randomized Controlled Trial", 0.85
    elif any(w in text_lower for w in
             ["cohort", "prospective", "retrospective", "longitudinal"]):
        return "Cohort Study", 0.70
    elif any(w in text_lower for w in
             ["review", "overview", "summary"]):
        return "Review Article", 0.60
    elif any(w in text_lower for w in
             ["case report", "case series", "case study"]):
        return "Case Report", 0.40
    else:
        return "Research Article", 0.65


def build_knowledge_base(out_dir: str = "data/processed", n_corpus: int = 5000, seed: int = 42):
    os.makedirs(out_dir, exist_ok=True)

    print("Loading pqa_artificial from qiaojin/PubMedQA (HuggingFace)...")
    corpus_data = load_dataset("qiaojin/PubMedQA", "pqa_artificial", split="train")
    print(f"Raw corpus size: {len(corpus_data)}")

    # Shuffle and take first n_corpus
    corpus_data = corpus_data.shuffle(seed=seed)
    corpus_data = corpus_data.select(range(n_corpus))
    print(f"Selected {len(corpus_data)} entries after shuffle (seed={seed})")

    chunk_texts = []
    metadata = []

    for item in tqdm(corpus_data, desc="Processing corpus"):
        contexts = item["context"]["contexts"]
        chunk_text = " ".join(contexts)
        if len(chunk_text) > 1000:
            chunk_text = chunk_text[:1000]

        pub_year = get_year_from_pmid(item["pubid"])
        evidence_type, evidence_weight = get_evidence_type(chunk_text)

        chunk_texts.append(chunk_text)
        metadata.append({
            "pubid": item["pubid"],
            "question": item["question"],
            "pub_year": pub_year,
            "evidence_type": evidence_type,
            "evidence_weight": evidence_weight,
            "long_answer": item.get("long_answer", ""),
        })

    print("Embedding 5000 chunks with all-MiniLM-L6-v2 (CPU)...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    embeddings = embedder.encode(
        chunk_texts,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    embeddings = np.array(embeddings, dtype=np.float32)

    print("Building FAISS IndexFlatIP...")
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    print("Building BM25 index...")
    tokenized_corpus = [text.lower().split() for text in chunk_texts]
    bm25 = BM25Okapi(tokenized_corpus)

    faiss.write_index(index, os.path.join(out_dir, "faiss_index.bin"))
    np.save(os.path.join(out_dir, "embeddings.npy"), embeddings)
    with open(os.path.join(out_dir, "metadata.pkl"), "wb") as f:
        pickle.dump(metadata, f)
    with open(os.path.join(out_dir, "bm25_index.pkl"), "wb") as f:
        pickle.dump(bm25, f)
    with open(os.path.join(out_dir, "corpus_chunks.pkl"), "wb") as f:
        pickle.dump(chunk_texts, f)

    years = [m["pub_year"] for m in metadata]
    ev_types = Counter(m["evidence_type"] for m in metadata)

    print(f"\nBuilt index: {len(metadata)} real PubMed chunks")
    print(f"Year range: {min(years)} - {max(years)}")
    print(f"Evidence types: {dict(ev_types)}")
    print("This is REAL data from qiaojin/PubMedQA pqa_artificial")
    return metadata, chunk_texts, index, bm25


if __name__ == "__main__":
    build_knowledge_base()
