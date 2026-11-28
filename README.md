# Project 4 — Deep Learning Systems

**Author:** Fouad Kouidmir

Forecasting next-day S&P 500 volatility with a recurrent neural network (LSTM) in PyTorch, and comparing a 1-layer baseline against a 2-layer variant.

## Problem

- **Task type:** sequential / time-series regression with an RNN (LSTM).
- **Input:** the previous 30 trading days × 4 features (log return, log high–low range, overnight gap, relative volume).
- **Target:** the next day's log high–low range (a volatility proxy).

## Dataset

- **File:** `SP500.csv` — daily S&P 500 index data (`Date, Close, High, Low, Open, Volume`), 24,532 rows from 1927-12-30 to 2025-08-29.
- **Source:** Yahoo Finance, ticker `^GSPC` (https://finance.yahoo.com/quote/%5EGSPC/history/, period "Max", daily). It can also be downloaded with `yfinance.download("^GSPC", period="max")`.
- **Used subset:** 1962-01-02 onward (about 16,000 days), because earlier rows only have closing prices (High = Low).
- **Split:** chronological 70 / 15 / 15 % into train, validation and test, with scaling fitted on the training period only.

## Results (test set)

| Model | MSE | R² | Direction accuracy | 5-seed MSE (mean ± SD) |
|---|---|---|---|---|
| Baseline LSTM, 1 layer | 0.188 | 0.520 | 70.3 % | 0.1924 ± 0.0047 |
| Experimental LSTM, 2 layers | 0.204 | 0.480 | 68.9 % | 0.1925 ± 0.0037 |
| Persistence reference | 0.257 | 0.346 | n/a | — |
| Train-mean reference | 0.511 | −0.301 | 62.0 % | — |

Both LSTMs clearly beat the references. The 2-layer model brings no reliable gain over the baseline and costs about 2.7× the parameters and 2× the training time.

## Project structure

| Path | Description |
|---|---|
| `deep_learning.ipynb` | Main notebook: data inspection, baseline, experiment, evaluation and summary (executed, with outputs) |
| `module_summary.pdf` | Analysis report with APA references |
| `requirements.txt` | Environment captured with `pip freeze` |
| `SP500.csv` | Dataset |
| `outputs/` | Figures exported from the notebook |

## How to run

Requires Python 3.11.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Open `deep_learning.ipynb` in VS Code (Jupyter extension) or any Jupyter front end, select the `.venv` kernel, and choose **Run All**. To run it headless instead:

```bash
jupyter nbconvert --to notebook --execute --inplace deep_learning.ipynb
```

The full notebook takes about 7 minutes on CPU, mostly because of the 5-seed comparison. If it uses CPU only, and random seeds are fixed, the results should reproduce.
