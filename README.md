# Crime Rate Prediction (Flask + HTML/JavaScript)

This is a web-based crime prediction system with:

- **Backend**: Flask REST API (Python) for data aggregation, ML model training, and predictions.
- **Frontend**: HTML/CSS/JavaScript with interactive Plotly charts.
- Features: Landing page with Get Started button, 4 tabs (Dashboard, Predictions, Analytics, Riskzone).

## Setup & Run

### Prerequisites
- Python 3.7+
- Pip

### Installation

1. Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

### Running the App

1. Start the Flask backend:

```powershell
.\.venv\Scripts\python.exe backend.py
```

2. Open your browser to **http://localhost:5000**

3. The app will:
   - Aggregate the raw CSV (first run only, ~5–10 sec)
   - Train the RandomForest model (first run only, ~10–15 sec)
   - Display the interactive dashboard

## Features

- **Landing Page**: Get Started button to navigate to main dashboard
- **Dashboard Tab**: KPI cards, top states, crime trends, crime type distribution
- **Predictions Tab**: Select state/district/crime-type, forecast 1–5 years ahead
- **Analytics Tab**: 8 interactive charts with state filter (crime types, arrests, severity, victim age, etc.)
- **Riskzone Tab**: Map showing top 7 high-risk districts + table

## Notes

- Data is loaded from `Indian_Crime_Dataset.csv` (tab-separated)
- Model is trained using scikit-learn RandomForest and cached for speed
- All charts use Plotly for interactivity
- Backend runs on Flask at http://localhost:5000
- No Spark (uses pandas for aggregation to save disk space)