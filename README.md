# FACT.CHECK: Fake News Detection (final year project code)

## 1. Setup
    python -m venv venv && venv\Scripts\activate      (Windows)   |   source venv/bin/activate (Mac/Linux)
    pip install -r requirements.txt

## 2. Data (download yourself, then place files as shown)
- ISOT "Fake and Real News Dataset" (Kaggle): put `True.csv` and `Fake.csv` in `data/isot/`
- LIAR dataset: put `train.tsv`, `valid.tsv`, `test.tsv` in `data/liar/` (optional, used for the cross-dataset test)

## 3. Train and compare (run in this order)
    python train_classical.py      # Logistic Regression, Naive Bayes, Random Forest, SVM -> results/classical_metrics.csv + confusion matrices
    python train_lstm.py           # BiLSTM, CPU, a few minutes per epoch
    python finetune_bert.py --max_samples 4000 --epochs 1     # CPU fallback; on Google Colab use --max_samples 20000

## 4. Serve
    python api.py        # http://localhost:5000/health  and  POST /predict  {"text": "..."}

## Report tips
- ISOT is easy: expect ~95-99%. Say why (single source, topic and style differences) and show the drop on LIAR (train ISOT, test LIAR). That drop is your main finding, not a failure.
- Explain every metric: precision (of articles called fake, how many were), recall (of fake articles, how many were caught), F1 (balance of both).
- We removed the "(Reuters)" prefix in data_utils.py because it leaks the answer.
