"""
Temporal-Evidence (TE) Retrieval Scorer for MedRAG-TE.
Augments cosine similarity with temporal recency and evidence hierarchy weights.
"""
import math
import numpy as np


class TEScorer:
    """
    Temporal-Evidence Retrieval Scorer.

    Score: S_te = cosine_sim * w_temporal * w_evidence

    Both weights are grounded in real metadata extracted from PubMed IDs
    and abstract text — not synthetic assignments.
    """

    def __init__(self, lambda_decay: float = 0.1, current_year: int = 2024):
        self.lambda_decay = lambda_decay
        self.current_year = current_year

    def temporal_weight(self, pub_year: int) -> float:
        return math.exp(-self.lambda_decay * (self.current_year - pub_year))

    def retrieve(
        self,
        query_embedding: np.ndarray,
        all_embeddings: np.ndarray,
        candidate_metadata: list,
        bm25_scores: np.ndarray = None,
        top_k: int = 5,
        mode: str = "te",
    ) -> list:
        """
        mode options:
          "cosine"        → S = cosine only (Naive RAG baseline)
          "bm25"          → S = bm25 only (BM25 baseline)
          "hybrid"        → S = 0.5*cosine_norm + 0.5*bm25_norm
          "te"            → S = cosine * w_temporal * w_evidence (PROPOSED)
          "te_notemporal" → S = cosine * w_evidence (ablation)
          "te_noevidence" → S = cosine * w_temporal (ablation)
        """
        n = len(candidate_metadata)
        cosine_scores = (all_embeddings @ query_embedding).astype(float)

        if mode == "bm25":
            if bm25_scores is None:
                raise ValueError("bm25_scores required for mode='bm25'")
            final_scores = bm25_scores.copy()

        elif mode == "hybrid":
            if bm25_scores is None:
                raise ValueError("bm25_scores required for mode='hybrid'")
            cos_max = cosine_scores.max() if cosine_scores.max() > 0 else 1.0
            bm25_max = bm25_scores.max() if bm25_scores.max() > 0 else 1.0
            cos_norm = cosine_scores / cos_max
            bm25_norm = bm25_scores / bm25_max
            final_scores = 0.5 * cos_norm + 0.5 * bm25_norm

        elif mode == "cosine":
            final_scores = cosine_scores.copy()

        elif mode in ("te", "te_notemporal", "te_noevidence"):
            final_scores = np.zeros(n, dtype=float)
            for i, meta in enumerate(candidate_metadata):
                cos = cosine_scores[i]
                w_t = self.temporal_weight(meta["pub_year"]) if mode != "te_notemporal" else 1.0
                w_e = meta["evidence_weight"] if mode != "te_noevidence" else 1.0
                final_scores[i] = cos * w_t * w_e

        else:
            raise ValueError(f"Unknown mode: {mode}")

        top_indices = np.argsort(final_scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            meta = candidate_metadata[idx]
            cos = cosine_scores[idx]
            w_t = self.temporal_weight(meta["pub_year"])
            w_e = meta["evidence_weight"]
            results.append({
                "index": int(idx),
                "metadata": meta,
                "scores": {
                    "cosine": float(cos),
                    "w_temporal": float(w_t),
                    "w_evidence": float(w_e),
                    "S_te": float(cos * w_t * w_e),
                    "final": float(final_scores[idx]),
                },
            })
        return results

    def explain(self, chunk_meta: dict, scores: dict) -> str:
        return (
            f"[PMID {chunk_meta['pubid']}] "
            f"Year: {chunk_meta['pub_year']} | "
            f"Type: {chunk_meta['evidence_type']} | "
            f"Cosine: {scores['cosine']:.3f} | "
            f"TemporalW: {scores['w_temporal']:.3f} | "
            f"EvidenceW: {scores['w_evidence']:.3f} | "
            f"Final: {scores['S_te']:.3f}"
        )
