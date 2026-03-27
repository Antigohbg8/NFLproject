# NFL Game Prediction & Fantasy Projection System

A full-stack NFL analytics platform combining a Flask web application with a multi-model machine learning backend. The system predicts game outcomes and projects player fantasy performance using ensemble methods, gradient boosting, deep neural networks, and live API data from the 2024 NFL season.

## Project Structure

```
NFLproject/
|-- app.py                             # Flask web app (WMA stat projections)
|-- templates/index.html               # Upload UI
|-- static/style.css                   # Styling
|-- training/
|   |-- playerLearning.py              # Player-level fantasy projections (5 models + API)
|   |-- TeamLearning.py                # Team-level game prediction with backtesting
|   |-- standardPrepModel.py           # Comprehensive ensemble/stacking model
|-- data/
|   |-- game_data.csv                  # 2023-2024 NFL game statistics
|-- requirements.txt
|-- PROJECT_WRITEUP.md                 # Detailed project documentation
```

## Components

### Web Application (`app.py`)
Flask app for quick stat projections using weighted moving averages with exponential decay. Enter a team's last 3 games and get projected stats for the next game.

### Player Projections (`training/playerLearning.py`)
Predicts individual player fantasy points using 5 regression models (RandomForest, GradientBoosting, KNN, DecisionTree, LinearRegression), blended 50/50 with RapidAPI season projections. Generates predictions for all 18 weeks with confidence intervals.

### Team Game Predictions (`training/TeamLearning.py`)
Predicts home win/loss outcomes using XGBoost (GPU), CatBoost (GPU), and a Keras DNN. Includes a walk-forward backtesting framework that trains on all prior weeks before predicting the current week, with per-week accuracy/F1/AUC tracking.

### Ensemble Model (`training/standardPrepModel.py`)
The most comprehensive pipeline: RandomForest, GradientBoosting, XGBoost, LightGBM, CatBoost, a DNN, plus VotingClassifier and StackingClassifier ensembles. Uses GridSearchCV for hyperparameter tuning, cumulative stat features, home/away differentials, and consensus voting across all models.

## Tech Stack

- **Python** / **Flask** -- web framework
- **TensorFlow/Keras** -- deep neural networks (GPU-accelerated)
- **XGBoost**, **LightGBM**, **CatBoost** -- gradient boosting (GPU-accelerated)
- **scikit-learn** -- RandomForest, GradientBoosting, KNN, ensembles, GridSearchCV, StandardScaler
- **NumPy** / **Pandas** -- data processing
- **SQLite** -- offensive and defensive player stat storage
- **RapidAPI** -- live NFL player projections
- **Matplotlib** -- training curve visualization

## Data Sources

- `game_data.csv` -- per-team game stats (yards, TDs, turnovers, possession, efficiency metrics)
- SQLite databases -- individual player offensive/defensive stats (not included; generated from API)
- RapidAPI (Tank01 NFL) -- season-long player fantasy projections

## Setup

```bash
pip install -r requirements.txt

# Web app
python app.py

# Training (requires SQLite databases and API key)
export RAPIDAPI_KEY=your_key_here
cd training
python standardPrepModel.py
```
