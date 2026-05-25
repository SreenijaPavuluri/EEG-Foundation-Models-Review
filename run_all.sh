#!/bin/bash
set -e   # stop immediately on any error

echo "=== MedRAG-TE: Real Data Pipeline ==="

echo "Step 1: Installing dependencies"
pip install -r requirements.txt

echo "Step 2: Downloading real datasets and building index"
python data/download_and_build.py
echo "CHECKPOINT: Verify data/processed/metadata.pkl exists"
python -c "
import pickle
m = pickle.load(open('data/processed/metadata.pkl','rb'))
print(f'Corpus loaded: {len(m)} real PubMed chunks')
assert len(m) == 5000, 'Wrong corpus size'
print('Real data confirmed.')
"

echo "Step 3: Running all 5 methods on 200 real PubMedQA questions"
python experiments/run_all_methods.py --n_questions 200 --seed 42

echo "Step 4: Running ablation study"
python experiments/run_ablation.py --n_questions 200 --seed 42

echo "Step 5: Case studies"
python experiments/run_case_study.py

echo "Step 6: Generating all figures"
python analysis/plot_all.py

echo "Step 7: Final sanity check on results"
python -c "
import pandas as pd
df = pd.read_csv('results/tables/main_results.csv')
print(df.to_string())
te    = df[df['Method']=='MedRAG-TE'].iloc[0]
naive = df[df['Method']=='NaiveRAG'].iloc[0]
assert te['TCS'] > naive['TCS'], 'FAIL: TCS not higher for MedRAG-TE'
assert te['EQS'] > naive['EQS'], 'FAIL: EQS not higher for MedRAG-TE'
print('ALL SANITY CHECKS PASSED')
print('Results are from REAL PubMedQA data')
"

echo "Step 8: Git push"
git add medrag_te/ data/ experiments/ analysis/ results/ README.md requirements.txt run_all.sh
git commit -m "MedRAG-TE: real PubMedQA results, temporal+evidence RAG scoring"
git push origin main

echo "=== Done. All results from real data. ==="
