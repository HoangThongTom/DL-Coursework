# IMDb Sentiment Analysis — DL Coursework

Binary sentiment classification with Embedding + LSTM + Linear. Extensions: GRU, BiLSTM and GloVe.

This repository is a starter scaffold only. EDA, preprocessing, models, training, evaluation and report are to be completed by the student.

## Setup (Windows PowerShell)

```powershell
git clone https://github.com/HoangThongTom/DL-Coursework.git
cd DL-Coursework
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/download_data.py
```

Dataset: https://ai.stanford.edu/~amaas/data/sentiment/ . Raw archive and extracted data stay local, not in Git. GloVe is optional: run the downloader with `--glove` when needed.

## Coursework checklist

- [ ] EDA
- [ ] Text preprocessing (fit vocabulary on training only)
- [ ] Embedding + LSTM + Linear baseline
- [ ] GRU and BiLSTM extensions
- [ ] GloVe experiments
- [ ] Evaluation and comparison

Keep the official test split separate; split validation from training. No results or trained models are supplied.
