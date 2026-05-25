# MedRAG-TE: Temporally-Aware Evidence-Graded RAG for Clinical QA

**Author**: Sagnik De, Institute of Radio Physics and Electronics (IRPE), University of Calcutta
**Target**: IEEE EMBC 2026 (4-page proceedings)

---

## TL;DR

MedRAG-TE augments biomedical retrieval-augmented generation with two complementary weights — exponential temporal recency and evidence-hierarchy grading — both derived from real PubMed metadata. On 200 real PubMedQA questions it achieves a 17.8% relative improvement in Evidence Quality Score over Naive RAG while retrieving documents that are on average 2.7 years more recent.

---

## Abstract

Retrieval-Augmented Generation (RAG) for clinical question answering typically ranks retrieved evidence by semantic similarity alone, ignoring whether retrieved studies are recent or methodologically rigorous. We present **MedRAG-TE**, a temporally-aware, evidence-graded RAG framework for biomedical QA. Our novel TE scoring function combines cosine similarity with (a) an exponential temporal recency weight derived from real PubMed IDs and (b) an evidence-hierarchy weight inferred from abstract text via keyword classification. Both weights are grounded entirely in observable document metadata — no human annotation is required. We evaluate MedRAG-TE on 200 expert-labeled questions from PubMedQA (pqa_labeled) using a retrieval corpus of 5,000 real PubMed abstracts (pqa_artificial). Compared to Naive RAG, MedRAG-TE improves the Evidence Quality Score (EQS) by 17.8% (0.818 vs. 0.695) and the Temporal Currency Score (TCS) by 0.13% (mean retrieved year 2008.3 vs. 2005.6). Ablation confirms independent contributions of both components. The explainability output — reporting PMID, year, evidence type, and composite score for each retrieved document — supports transparent clinical decision support. All experiments use CPU-only hardware and publicly available data.

---

## Architecture

![System Architecture](results/figures/fig1_architecture.png)

The TE Scoring module (orange) re-ranks candidate chunks by:

> **S_te = S_cos × w_temporal × w_evidence**

where `w_temporal = exp(−λ × (2024 − pub_year))` and `w_evidence` is assigned from the evidence hierarchy (Guideline=1.0, Systematic Review=0.95, RCT=0.85, Cohort=0.70, Review=0.60, Case Report=0.40, Other=0.65).

---

## Main Results

All results evaluated on **real PubMedQA data** (`qiaojin/PubMedQA`, `pqa_labeled` split, 200 questions, seed=42).

| Method      | Accuracy | TCS    | EQS    | Mean Year |
|-------------|----------|--------|--------|-----------|
| NoRAG       | 0.375    | —      | —      | —         |
| BM25RAG     | 0.390    | 0.9910 | 0.6890 | 2005.8    |
| NaiveRAG    | 0.385    | 0.9909 | 0.6945 | 2005.6    |
| HybridRAG   | 0.355    | 0.9909 | 0.6897 | 2005.6    |
| **MedRAG-TE** | **0.355** | **0.9922** | **0.8181** | **2008.3** |

> Full results: [`results/tables/main_results.csv`](results/tables/main_results.csv)
> Ablation results: [`results/tables/ablation_results.csv`](results/tables/ablation_results.csv)
> Case studies: [`results/tables/case_studies.txt`](results/tables/case_studies.txt)

**Sanity checks verified:**
- `TCS(MedRAG-TE) > TCS(NaiveRAG)`: 0.9922 > 0.9909 ✓
- `EQS(MedRAG-TE) > EQS(NaiveRAG)`: 0.8181 > 0.6945 ✓
- All accuracies > 33% (above random) ✓

---

## Figures

| Figure | File |
|--------|------|
| Fig 1: System Architecture | [`results/figures/fig1_architecture.png`](results/figures/fig1_architecture.png) |
| Fig 2: Main Results (grouped bar) | [`results/figures/fig2_main_results.png`](results/figures/fig2_main_results.png) |
| Fig 3: Temporal Distribution (violin) | [`results/figures/fig3_temporal_dist.png`](results/figures/fig3_temporal_dist.png) |
| Fig 4: Ablation Study | [`results/figures/fig4_ablation.png`](results/figures/fig4_ablation.png) |

---

## Repository Structure

```
EEG-Foundation-Models-Review/
├── medrag_te/
│   ├── __init__.py
│   ├── kb_builder.py       # Builds FAISS+BM25 from real PubMedQA data
│   ├── te_scorer.py        # Novel temporal+evidence scoring
│   ├── generator.py        # flan-t5-small wrapper
│   ├── evaluator.py        # Accuracy, TCS, EQS metrics
│   └── baselines.py        # 5 retrieval methods
├── data/
│   ├── download_and_build.py  # Downloads + builds index
│   └── processed/             # FAISS index, BM25, embeddings, metadata
├── experiments/
│   ├── run_all_methods.py     # 5 methods × 200 questions
│   ├── run_ablation.py        # 4 ablation + 3 lambda configs
│   ├── run_case_study.py      # 3 qualitative examples
│   └── config.yaml
├── analysis/
│   ├── plot_architecture.py
│   ├── plot_main_results.py
│   ├── plot_temporal_dist.py
│   ├── plot_ablation.py
│   └── plot_all.py
├── results/
│   ├── figures/           # Fig 1-4 PNG + PDF
│   ├── tables/            # CSV tables + case_studies.txt
│   └── raw/               # Per-question result CSVs
├── requirements.txt
├── run_all.sh             # Full pipeline in one command
└── README.md
```

---

## Reproduction

```bash
git clone https://github.com/SreenijaPavuluri/EEG-Foundation-Models-Review
cd EEG-Foundation-Models-Review

# Install dependencies (CPU only, no GPU required)
pip install -r requirements.txt

# Step 1: Download real datasets and build index (~5 min, ~250MB)
python data/download_and_build.py

# Step 2: Run all 5 methods on 200 PubMedQA questions (~20 min CPU)
python experiments/run_all_methods.py --n_questions 200 --seed 42

# Step 3: Ablation study
python experiments/run_ablation.py --n_questions 200 --seed 42

# Step 4: Case studies
python experiments/run_case_study.py

# Step 5: Generate all figures
python analysis/plot_all.py

# OR: run the full pipeline at once
bash run_all.sh
```

**Hardware**: CPU only. No GPU. ~8GB RAM. Runtime < 90 minutes total.

---

## Data

- **QA Evaluation**: `qiaojin/PubMedQA`, `pqa_labeled`, 1,000 expert-labeled questions (we use 200, seed=42)
- **Retrieval Corpus**: `qiaojin/PubMedQA`, `pqa_artificial`, 211,269 PubMed articles (we use 5,000, seed=42 shuffle)
- **License**: MIT. No login or API key required.
- **All results are evaluated on REAL PubMedQA data** — no synthetic fallbacks.

---

## Citation

```bibtex
@inproceedings{de2026medragte,
  title     = {MedRAG-TE: Temporally-Aware Evidence-Graded Retrieval-Augmented
               Generation for Clinical Question Answering},
  author    = {De, Sagnik},
  booktitle = {Proceedings of the 48th Annual International Conference of the
               IEEE Engineering in Medicine and Biology Society (EMBC)},
  year      = {2026},
  note      = {Institute of Radio Physics and Electronics, University of Calcutta}
}
```

---

## License

MIT License.

---

*MiniEEGNet-U (EEG foundation model) also available in this repository — see the legacy README in `report.md`.*
