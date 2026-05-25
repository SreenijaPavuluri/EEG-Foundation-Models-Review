"""
Baseline retrieval methods for MedRAG-TE.
All 5 methods use identical flan-t5-small generator.
"""
import numpy as np
from typing import List, Dict, Optional
from .te_scorer import TEScorer


def retrieve_norag(question: str) -> List[Dict]:
    return []


def retrieve_naive_rag(
    query_embedding: np.ndarray,
    all_embeddings: np.ndarray,
    metadata: List[Dict],
    top_k: int = 5,
) -> List[Dict]:
    scores = (all_embeddings @ query_embedding).astype(float)
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [
        {
            "index": int(i),
            "metadata": metadata[i],
            "scores": {"cosine": float(scores[i]), "w_temporal": 1.0, "w_evidence": 1.0, "S_te": float(scores[i]), "final": float(scores[i])},
        }
        for i in top_indices
    ]


def retrieve_bm25(
    query_tokens: List[str],
    bm25,
    metadata: List[Dict],
    top_k: int = 5,
) -> List[Dict]:
    scores = np.array(bm25.get_scores(query_tokens), dtype=float)
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [
        {
            "index": int(i),
            "metadata": metadata[i],
            "scores": {"cosine": 0.0, "w_temporal": 1.0, "w_evidence": 1.0, "S_te": float(scores[i]), "final": float(scores[i])},
        }
        for i in top_indices
    ]


def retrieve_hybrid(
    query_embedding: np.ndarray,
    all_embeddings: np.ndarray,
    query_tokens: List[str],
    bm25,
    metadata: List[Dict],
    top_k: int = 5,
) -> List[Dict]:
    cos_scores = (all_embeddings @ query_embedding).astype(float)
    bm25_scores = np.array(bm25.get_scores(query_tokens), dtype=float)

    cos_max = cos_scores.max() if cos_scores.max() > 0 else 1.0
    bm25_max = bm25_scores.max() if bm25_scores.max() > 0 else 1.0
    combined = 0.5 * (cos_scores / cos_max) + 0.5 * (bm25_scores / bm25_max)

    top_indices = np.argsort(combined)[::-1][:top_k]
    return [
        {
            "index": int(i),
            "metadata": metadata[i],
            "scores": {"cosine": float(cos_scores[i]), "w_temporal": 1.0, "w_evidence": 1.0, "S_te": float(combined[i]), "final": float(combined[i])},
        }
        for i in top_indices
    ]


def retrieve_medrag_te(
    query_embedding: np.ndarray,
    all_embeddings: np.ndarray,
    metadata: List[Dict],
    scorer: TEScorer,
    top_k: int = 5,
    mode: str = "te",
    bm25_scores: Optional[np.ndarray] = None,
) -> List[Dict]:
    return scorer.retrieve(
        query_embedding=query_embedding,
        all_embeddings=all_embeddings,
        candidate_metadata=metadata,
        bm25_scores=bm25_scores,
        top_k=top_k,
        mode=mode,
    )
