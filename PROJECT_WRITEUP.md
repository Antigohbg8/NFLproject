# NFL Game Prediction & Fantasy Projection System

## Overview

A full-stack NFL analytics platform that predicts game outcomes and projects player fantasy performance across an entire 18-week NFL season. The system combines a Flask web application for quick stat projections with a GPU-accelerated machine learning backend that trains and evaluates **8+ models** -- including gradient-boosted trees, deep neural networks, and meta-ensemble methods -- against historical game data, individual player statistics, and live API projections.

Built for the 2024 NFL season using 2023-2024 game data.

---

## Problem Statement

NFL game prediction is a high-dimensional problem: outcomes depend on team-level stats (yards, turnovers, efficiency), individual player performance, matchup-specific dynamics (home vs. away, offensive strengths vs. defensive weaknesses), and week-to-week variance. No single model captures all these signals well. This project attacks the problem from three angles -- team-level classification, player-level regression, and ensemble consensus -- to produce robust, multi-model predictions with confidence intervals.

---

## System Architecture

```
+--------------------------------------------------------------------+
|                        Data Layer                                   |
|  +--------------+  +---------------------+  +------------------+   |
|  | game_data.csv|  | SQLite DBs          |  | RapidAPI (Tank01)|   |
|  | (team stats) |  | offensive_player_   |  | NFL live stats & |   |
|  |              |  | stats.db            |  | season projections|  |
|  |              |  | defensive_player_   |  |                  |   |
|  |              |  | stats.db            |  |                  |   |
|  +------+-------+  +--------+-----------+   +--------+---------+  |
+---------+------------------+-------------------------+-------------+
          |                  |                         |
          v                  v                         v
+--------------------------------------------------------------------+
|                     Training Pipelines                              |
|                                                                     |
|  +-----------------+  +------------------+  +------------------+    |
|  | standardPrep    |  | TeamLearning.py  |  | playerLearning   |   |
|  | Model.py        |  |                  |  | .py              |   |
|  |                 |  | XGBoost (GPU)    |  |                  |   |
|  | 7 models +      |  | CatBoost (GPU)   |  | 5 regressors +   |   |
|  | VotingClassifier|  | Keras DNN        |  | API blend        |   |
|  | StackingClf     |  | Walk-forward     |  | ThreadPool       |   |
|  | GridSearchCV    |  | backtesting      |  | async execution  |   |
|  +--------+--------+  +--------+---------+  +--------+---------+   |
|           |                    |                      |             |
|           v                    v                      v             |
|     predictions_week_    backtesting_results    all_weeks_          |
|     {1..18}.csv          .csv                  predictions.csv     |
+--------------------------------------------------------------------+
          |
          v
+--------------------------------------------------------------------+
|                     Web Application                                 |
|  +--------------------------------------------------------------+  |
|  |  Flask (port 5000)                                            |  |
|  |  Manual stat entry -> Weighted Moving Average -> projections  |  |
|  +--------------------------------------------------------------+  |
+--------------------------------------------------------------------+
```

---

## Technologies & Tools

### Languages
- **Python 3** -- all backend logic, training pipelines, and web server

### Machine Learning Frameworks
- **TensorFlow / Keras** -- deep neural networks with GPU acceleration, batch normalization, dropout, early stopping, and class-weight balancing
- **XGBoost** -- gradient-boosted trees with GPU acceleration (`tree_method='gpu_hist'`)
- **LightGBM** -- Microsoft's high-performance gradient boosting framework
- **CatBoost** -- Yandex's gradient boosting with native GPU support

### scikit-learn
- **Models:** RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor, KNeighborsRegressor, DecisionTreeRegressor, LinearRegression, LogisticRegression
- **Ensembles:** VotingClassifier (soft voting), StackingClassifier (with logistic regression meta-learner)
- **Tuning:** GridSearchCV with KFold cross-validation
- **Preprocessing:** StandardScaler, LabelEncoder, OneHotEncoder, SimpleImputer
- **Evaluation:** accuracy_score, f1_score, roc_auc_score, mean_squared_error, classification_report, confusion_matrix

### Data & Storage
- **Pandas** -- data loading, feature engineering, merge/join operations
- **NumPy** -- numerical computation, confidence interval calculation
- **SQLite** -- persistent storage for offensive and defensive player stats
- **CSV** -- game-level team statistics, prediction outputs

### External APIs
- **RapidAPI (Tank01 NFL)** -- live NFL player projections, season-long fantasy point estimates, used to blend with model predictions 50/50

### Web Framework
- **Flask** -- web application with Jinja2 templating
- **HTML5 / CSS3** -- form-based UI with input validation

### Infrastructure
- **GPU acceleration** -- TensorFlow, XGBoost, and CatBoost configured for CUDA GPU training
- **Concurrent execution** -- `asyncio` + `ThreadPoolExecutor` (100 workers) for parallel player predictions
- **joblib** -- model serialization for XGBoost and CatBoost
- **matplotlib** -- training loss/accuracy curve visualization

---

## Machine Learning Models - In Depth

### Pipeline 1: Comprehensive Ensemble (`standardPrepModel.py`)

**Task:** Binary classification -- predict whether the home team wins.

**Data pipeline:**
1. Load `game_data.csv` + SQLite offensive/defensive player stats
2. Convert string-format stats ("x-y" penalties, "MM:SS" possession) to numeric
3. Impute missing values (mean for numeric, mode for categorical)
4. Aggregate player stats to team level per game
5. Encode teams (LabelEncoder + OneHotEncoder)
6. Engineer home/away differential features
7. StandardScaler normalization

**Models trained:**

| Model | Configuration |
|-------|--------------|
| RandomForest | GridSearchCV over n_estimators=[50,100], max_depth=[None,10,20], min_samples_split=[2,5] |
| GradientBoosting | GridSearchCV over n_estimators=[50,100], learning_rate=[0.05,0.1], max_depth=[3,5] |
| XGBoost | 1000 estimators, GPU-accelerated (`gpu_hist`) |
| LightGBM | Default config |
| CatBoost | GPU-accelerated, 1000 iterations |
| DNN | Dense(64->32->16->2) with BatchNormalization, Dropout(0.3), softmax output, Adam, early stopping, class-weight balancing |
| **VotingClassifier** | Soft voting across RF + GB + XGBoost + LightGBM + CatBoost |
| **StackingClassifier** | RF + GB + XGBoost + LightGBM + CatBoost -> LogisticRegression meta-learner |

**Prediction output:** For each of 18 weeks, generates per-game predictions from every model plus a consensus pick with confidence scores. Outputs to `predictions_week_{n}.csv`.

**Feature engineering highlights:**
- Cumulative season stats (passing yards, rushing TDs, sacks, turnovers, etc.) computed up to the current week for each team
- Home/away stat differentials (home_cumulative - away_cumulative)
- Full 18-week NFL schedule hardcoded for automated week-by-week prediction

---

### Pipeline 2: Team Backtesting (`TeamLearning.py`)

**Task:** Binary classification with walk-forward validation.

**Key differentiator:** A **backtesting framework** that simulates real-world usage -- for each week, the model trains only on data from prior weeks, then predicts the current week. This prevents data leakage and gives realistic accuracy estimates.

**Models:**

| Model | Configuration |
|-------|--------------|
| XGBoost | 1000 estimators, max_depth=16, lr=0.01, GPU |
| CatBoost | 1000 iterations, depth=16, lr=0.01, GPU |
| DNN | Dense(256->128->64->32->1), Dropout(0.3), sigmoid output, Adam |

**Backtesting loop:**
```
For each week W (2 through 18):
    Train set = all games where week < W
    Test set  = games where week == W
    Scale features (StandardScaler)
    Train all 3 models
    Record accuracy, F1, AUC per model
    Save model checkpoints (.joblib, .h5)
    Generate loss/accuracy curves per week
```

**Outputs:**
- `backtesting_results.csv` -- per-week accuracy/F1/AUC for each model
- `plots/` -- XGBoost loss curves, CatBoost loss curves, DNN loss/accuracy curves, feature importance charts
- Per-week model checkpoints

---

### Pipeline 3: Player Fantasy Projections (`playerLearning.py`)

**Task:** Regression -- predict individual player fantasy points.

**Models:**

| Model | Type |
|-------|------|
| RandomForest | 100 estimators, regression |
| GradientBoosting | 100 estimators, regression |
| KNeighbors | k=5, regression |
| DecisionTree | Regression |
| LinearRegression | Baseline |

**Key features:**
- **API integration:** Fetches season-long fantasy projections from the Tank01 NFL API (RapidAPI), calculates per-game averages, and blends them 50/50 with model predictions for a consensus score
- **Opponent-aware:** Forecasts the opposing team's defensive stats (mean of last 3 games) and includes them as features
- **Confidence intervals:** Computes 95% confidence intervals from the standard deviation across all 5 model predictions
- **Concurrent execution:** Uses `ThreadPoolExecutor` with 100 workers for parallel player prediction across the full roster
- **Full-season scope:** Generates predictions for every player in every game across all 18 weeks, handling bye weeks

**Player features:** encoded name, team, pass attempts, completions, yards, TDs, INTs, rush attempts, yards, TDs, receptions, receiving yards, TDs, targets, plus opponent defensive stats

**Output:** `all_weeks_predictions.csv` -- per-player, per-week projections with per-model predictions, consensus score, and confidence interval

---

### Web Application (`app.py`)

**Task:** Quick-reference stat projection tool.

Users enter 7 stats (points scored, points allowed, turnovers, field goals, passing/rushing/special teams TDs) from a team's last 3 games. The system applies a **weighted moving average** with exponential decay (factor=0.7), giving ~46% weight to the most recent game, ~32% to the second, and ~22% to the oldest.

---

## Data Sources & Feature Engineering

### Game Data (`game_data.csv`)
546 rows of per-team game stats from the 2023-2024 NFL season:

| Feature | Description |
|---------|-------------|
| totalYards | Total offensive yards |
| rushingAttempts / rushingYards | Ground game volume |
| passingYards / passCompletionsAndAttempts | Passing efficiency (converted from "x-y" to ratio) |
| thirdDownEfficiency / fourthDownEfficiency | Conversion rates (converted from "x-y" to ratio) |
| redZoneScoredAndAttempted | Red zone efficiency (converted from "x-y" to ratio) |
| possession | Time of possession (converted from "MM:SS" to total minutes) |
| turnovers / interceptionsThrown / fumblesLost | Turnover metrics |
| penalties / sacksAndYardsLost | Discipline metrics |
| home_win | Binary target variable |

### Player Stats (SQLite)
- `offensive_player_stats.db` -- per-player, per-game passing/rushing/receiving stats
- `defensive_player_stats.db` -- per-player, per-game tackles, sacks, interceptions, forced fumbles

### Engineered Features
- **Cumulative stats:** Season-to-date totals per team (e.g., `cum_pass_yards` through week N)
- **Home/away differentials:** Difference between home and away team cumulative stats
- **Opponent defense forecast:** Mean of opponent's last 3 games' defensive stats
- **API blend:** 50/50 average of model prediction and RapidAPI season projection

---

## Key Technical Accomplishments

- **Trained and evaluated 8+ ML models** (RandomForest, GradientBoosting, XGBoost, LightGBM, CatBoost, Keras DNN, VotingClassifier, StackingClassifier) for NFL game outcome prediction
- **Built a walk-forward backtesting framework** that simulates real-time prediction by training only on prior-week data, producing per-week accuracy/F1/AUC metrics without data leakage
- **Implemented GPU-accelerated training** for XGBoost (`gpu_hist`), CatBoost (`task_type='GPU'`), and TensorFlow with dynamic memory growth
- **Engineered cumulative and differential features** from raw game stats, converting string-format efficiency metrics to numeric ratios and building home/away stat differentials
- **Integrated live API data** from RapidAPI (Tank01 NFL) for real-time player projection blending, combining model predictions with expert fantasy projections at a 50/50 ratio with confidence intervals
- **Parallelized player predictions** using asyncio and ThreadPoolExecutor (100 workers) to generate season-wide projections across all players and all 18 weeks concurrently
- **Applied ensemble and meta-learning techniques**: soft-voting across 5 base models and a stacking classifier with logistic regression meta-learner
- **Performed hyperparameter tuning** with GridSearchCV and 5-fold cross-validation for RandomForest and GradientBoosting
- **Built a Flask web app** for real-time stat projections using weighted moving averages with exponential decay

---

## Skills Demonstrated

- Supervised learning (classification and regression)
- Gradient boosting (XGBoost, LightGBM, CatBoost)
- Deep neural networks (TensorFlow/Keras)
- Ensemble methods (voting, stacking)
- Hyperparameter tuning (GridSearchCV, KFold CV)
- Walk-forward backtesting / time-series validation
- Feature engineering (cumulative stats, differentials, string-to-numeric conversion)
- GPU-accelerated training (CUDA)
- API integration (RapidAPI)
- Concurrent/parallel processing (asyncio, ThreadPoolExecutor)
- Data preprocessing (StandardScaler, LabelEncoder, OneHotEncoder, imputation)
- SQLite database usage
- Python web development (Flask)
- Data visualization (matplotlib)
- Model serialization and deployment (joblib, h5)

---

## Potential Resume Bullet Points

- Built an NFL game prediction system using 8+ machine learning models (XGBoost, CatBoost, LightGBM, Keras DNN, ensemble/stacking classifiers) with GPU-accelerated training, achieving consensus predictions with confidence scores across all 18 weeks of the NFL season
- Designed a walk-forward backtesting framework that trains only on prior-week data to evaluate model accuracy without data leakage, tracking per-week accuracy, F1, and AUC metrics
- Engineered cumulative and differential features from raw game statistics, converting string-format efficiency metrics to numeric ratios and building home/away team differentials for improved prediction accuracy
- Integrated live RapidAPI NFL data to blend model predictions 50/50 with expert fantasy projections, producing per-player weekly forecasts with 95% confidence intervals using parallelized execution (100-thread pool)
- Implemented ensemble learning with VotingClassifier and StackingClassifier (logistic regression meta-learner) across 5 base models, plus GridSearchCV hyperparameter tuning with 5-fold cross-validation
- Developed a Flask web application for real-time team stat projections using weighted moving averages with exponential decay, providing a quick-reference analytics tool

---

## How to Run

### Web Application
```bash
pip install flask numpy
python app.py
# Navigate to http://127.0.0.1:5000
```

### Training Pipelines
```bash
pip install -r requirements.txt

# Set API key for player projections
export RAPIDAPI_KEY=your_key_here

# Run comprehensive model (requires game_data.csv and SQLite DBs)
cd training
python standardPrepModel.py

# Run player projections
python playerLearning.py

# Run backtesting
python TeamLearning.py
```

Note: Training requires `offensive_player_stats.db` and `defensive_player_stats.db` SQLite databases (generated from API data collection, not included in repo). GPU acceleration requires CUDA-compatible hardware.
