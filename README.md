Natural-Language Sentiment Analyzer
===================================

This project provides an end-to-end workflow for training and serving a sentiment-analysis model for short product-style reviews. It contains:

- a small, labelled dataset (`data/sample_reviews.csv`) that demonstrates the expected format
- a training pipeline (`train.py`) that cleans text, creates a TF–IDF representation, and trains a logistic-regression classifier
- an inference service (`app/main.py`) exposing both REST and minimal HTML interfaces via FastAPI
- utility scripts for evaluation and interactive testing

Quick start
-----------

1. Create and activate a Python 3.9+ environment.
2. Install dependencies: `pip install -r requirements.txt`.
3. Train a model (writes to `models/sentiment_model.joblib`): `python train.py`.
4. Launch the API: `uvicorn app.main:app --reload`.

Once running, open http://127.0.0.1:8000/ to access the simple web form, or send JSON to `POST /predict` with `{"text": "your review"}`.

Project layout
--------------

```
sentiment-analyzer/
├── app/
│   ├── main.py            # FastAPI app serving HTML and REST endpoints
│   └── views.py           # Minimal HTML rendering helpers
├── data/
│   └── sample_reviews.csv # Example labelled dataset (text,label)
├── models/
│   └── sentiment_model.joblib  # Generated after training
├── scripts/
│   └── evaluate.py        # Additional evaluation/report script
├── train.py               # Model training entry point
├── requirements.txt
└── README.md
```

Extending
---------

- Replace `data/sample_reviews.csv` with a larger labelled dataset in the same format.
- Adjust preprocessing, vectorizers, or models inside `train.py` (e.g., swap in transformers).
- Add authentication or persistent storage around the API as needed.

License
-------

MIT License (add your preferred terms here).
