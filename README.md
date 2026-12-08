# No-Show Risk Console

A small full-stack app for predicting medical appointment no-shows: a Python/Flask
backend with a scikit-learn Random Forest model, and an HTML/CSS/JS dashboard where
you enter a patient's appointment details and see the predicted no-show risk on a
live gauge.

The dashboard is intentionally kept to just the patient intake form and the risk
gauge — no feature-importance chart or model-metrics panel is shown on the page.

## Folder structure

```
noshow_webapp/
├── app.py                 # Flask server + API endpoints
├── train_model.py         # Trains the model, run this first
├── requirements.txt
├── data/
│   └── KaggleV2-May-2016.csv   # dataset (synthetic sample included — see note below)
├── model/                 # created by train_model.py
│   ├── model.pkl
│   ├── meta.json
│   └── stats.json         # written for reference, not shown in the UI
├── templates/
│   └── index.html
└── static/
    ├── css/style.css
    └── js/script.js
```

## How to run it

**1. Open a terminal and go into the project folder**

```bash
cd noshow_webapp
```

**2. (Recommended) create a virtual environment**

```bash
python -m venv venv
source venv/bin/activate      # on Windows: venv\Scripts\activate
```

**3. Install the Python dependencies**

```bash
pip install -r requirements.txt
```

**4. Train the model** (only needs to be done once, or again whenever you
change the dataset)

```bash
python train_model.py
```

This reads `data/KaggleV2-May-2016.csv`, engineers features, trains a Random
Forest classifier, and writes `model/model.pkl`, `model/meta.json`, and
`model/stats.json`. You'll see the held-out test metrics printed in the
terminal.

**5. Start the web app**

```bash
python app.py
```

**6. Open the dashboard**

Go to **http://127.0.0.1:5000** in your browser. Fill in the patient/appointment
form on the left and click **Estimate risk** — the gauge on the right updates
with the predicted no-show probability and risk level (Low / Moderate / High).

To stop the server, press `Ctrl+C` in the terminal.

## About the dataset

`data/KaggleV2-May-2016.csv` included here is a **synthetically generated**
dataset (20,000 rows) built to match the structure and rough statistical
patterns of the real Kaggle "Medical Appointment No Shows" dataset
(same 14 columns, ~80/20 show/no-show split). It's meant so you can run the
whole project immediately without needing a Kaggle account.

To use the real data instead:
1. Download it from Kaggle: https://www.kaggle.com/datasets/joniarroba/noshowappointments
2. Replace `data/KaggleV2-May-2016.csv` with the downloaded file (same filename,
   same column names).
3. Re-run `python train_model.py` to retrain on the real data.

## How it works

- **train_model.py** cleans the data, engineers features (waiting days between
  booking and appointment, neighbourhood frequency encoding, etc.), trains a
  Random Forest classifier, and saves the model plus dashboard stats
  (feature importance, accuracy/precision/recall/F1/ROC-AUC) to `model/`.
- **app.py** loads the trained model and exposes:
  - `GET /` — the dashboard page
  - `POST /api/predict` — takes patient/appointment details as JSON, returns
    a no-show probability and risk level
- **templates/index.html + static/** — the intake form and the animated risk
  gauge, all vanilla HTML/CSS/JS (no frontend build step needed).
