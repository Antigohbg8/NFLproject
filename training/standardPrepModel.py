import pandas as pd
import sqlite3
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import to_categorical
from sklearn.utils import class_weight
import matplotlib.pyplot as plt
import gc  # Garbage collector interface
import warnings
import tensorflow as tf

warnings.filterwarnings('ignore')

# Check if TensorFlow is using the GPU
print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))

# Load the game data CSV
game_data = pd.read_csv('game_data.csv')

# Set up the SQLite database connections
offensive_db_conn = sqlite3.connect('offensive_player_stats.db')
defensive_db_conn = sqlite3.connect('defensive_player_stats.db')

# Load offensive player stats into DataFrames
offensive_stats = pd.read_sql_query('SELECT * FROM offensive_player_stats', offensive_db_conn)
defensive_stats = pd.read_sql_query('SELECT * FROM defensive_player_stats', defensive_db_conn)

# Close database connections
offensive_db_conn.close()
defensive_db_conn.close()

# Function to convert 'HH:MM' to total minutes
def convert_possession_to_minutes(possession):
    try:
        minutes = int(possession.split(':')[0]) * 60 + int(possession.split(':')[1])
    except:
        minutes = np.nan
    return minutes

# Apply the conversion to the 'possession' column
game_data['possession'] = game_data['possession'].apply(convert_possession_to_minutes)

# Convert columns with 'x-y' format to percentages in the game data
def convert_to_percentage(df, column_name):
    new_col = df[column_name].str.split('-', expand=True)
    new_col = new_col.replace('', np.nan)
    new_col = new_col.astype(float)
    return new_col[0] / new_col[1]

columns_to_convert = [
    'penalties', 'sacksAndYardsLost', 'thirdDownEfficiency',
    'redZoneScoredAndAttempted', 'fourthDownEfficiency', 'passCompletionsAndAttempts'
]

for column in columns_to_convert:
    game_data[column] = convert_to_percentage(game_data, column)

# Handle NaN, infinite, or too large values
game_data.replace([np.inf, -np.inf], np.nan, inplace=True)

# Identify numerical and categorical columns
numeric_cols = game_data.select_dtypes(include=['float64', 'int64']).columns
categorical_cols = game_data.select_dtypes(include=['object']).columns

# Impute numerical columns with mean
imputer_num = SimpleImputer(strategy='mean')
game_data[numeric_cols] = imputer_num.fit_transform(game_data[numeric_cols])

# Impute categorical columns with the most frequent value
imputer_cat = SimpleImputer(strategy='most_frequent')
game_data[categorical_cols] = imputer_cat.fit_transform(game_data[categorical_cols])

# Calculate aggregate stats for offensive and defensive players
offensive_agg = offensive_stats.groupby(['game_id', 'team_abv']).agg({
    'pass_yards': 'sum',
    'rush_yards': 'sum',
    'rec_yards': 'sum',
    'pass_tds': 'sum',
    'rush_tds': 'sum',
    'rec_tds': 'sum'
}).reset_index()

defensive_agg = defensive_stats.groupby(['game_id', 'team_abv']).agg({
    'tackles': 'sum',
    'sacks': 'sum',
    'interceptions': 'sum',
    'forced_fumbles': 'sum',
    'fumble_recoveries': 'sum'
}).reset_index()

# Merge aggregated stats back into the game data
game_data = pd.merge(game_data, offensive_agg, on=['game_id', 'team_abv'], how='left')
game_data = pd.merge(game_data, defensive_agg, on=['game_id', 'team_abv'], how='left')

# Fill NaN values after merging
game_data[numeric_cols] = game_data[numeric_cols].fillna(0)

# Extract home and away teams from game_id
game_data['home_team'] = game_data['game_id'].apply(lambda x: x.split('@')[1].split('_')[0])
game_data['away_team'] = game_data['game_id'].apply(lambda x: x.split('@')[0].split('_')[1])

# Combine all possible team abbreviations for fitting the LabelEncoder
all_teams = pd.concat([
    game_data['home_team'], game_data['away_team'], game_data['team_abv']
]).unique()

# Fit the LabelEncoder on all unique teams
label_encoder = LabelEncoder()
label_encoder.fit(all_teams)

# Encode team abbreviations and home/away teams
game_data['team_abv_encoded'] = label_encoder.transform(game_data['team_abv'])
game_data['home_team_encoded'] = label_encoder.transform(game_data['home_team'])
game_data['away_team_encoded'] = label_encoder.transform(game_data['away_team'])

# One-hot encode team abbreviations
encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
team_abv_encoded = encoder.fit_transform(game_data[['team_abv']])
team_abv_df = pd.DataFrame(team_abv_encoded, columns=encoder.get_feature_names_out(['team_abv']))

# Concatenate the encoded team abbreviations back to the game_data
game_data = pd.concat([game_data.reset_index(drop=True), team_abv_df.reset_index(drop=True)], axis=1)
game_data.drop('team_abv', axis=1, inplace=True)

# Identify numerical columns in game_data
numerical_columns = game_data.select_dtypes(include=[np.number]).columns.tolist()

# Ensure that numerical columns are indeed numeric
game_data[numerical_columns] = game_data[numerical_columns].apply(pd.to_numeric, errors='coerce')

# Fill NaN values in numerical columns with zeros
game_data[numerical_columns] = game_data[numerical_columns].fillna(0)

# Define the columns for home and away teams before adding prefixes
home_columns = ['team_abv_encoded', 'pass_yards', 'rush_yards', 'rec_yards', 'pass_tds', 'rush_tds', 'rec_tds',
                'tackles', 'sacks', 'interceptions', 'forced_fumbles', 'fumble_recoveries']
away_columns = home_columns.copy()  # Assuming the same stats are available for away teams

# Add prefixes to home and away team data
for col in home_columns:
    game_data['home_' + col] = game_data[col]
    game_data['away_' + col] = game_data[col]  # Adjust this if you have separate columns for away team stats

# Now, drop the original columns to avoid confusion
game_data.drop(columns=home_columns, inplace=True)

def combine_team_stats(game_data):
    # Extract home and away team data with prefixes
    home_team_data = game_data.filter(regex='^home_').copy()
    away_team_data = game_data.filter(regex='^away_').copy()
    
    # Ensure columns are aligned for subtraction
    common_columns = home_team_data.columns.intersection(away_team_data.columns)
    
    # Select only numerical columns in common columns
    numeric_common_columns = home_team_data[common_columns].select_dtypes(include=[np.number]).columns
    
    # Subtract away team data from home team data for numeric columns
    diff_data = (home_team_data[numeric_common_columns] - away_team_data[numeric_common_columns]).add_prefix('diff_')
    
    # Combine home, away, and difference data
    combined_data = pd.concat([home_team_data, away_team_data, diff_data], axis=1)
    
    return combined_data

# Prepare the combined training data with difference features
combined_game_data = combine_team_stats(game_data)

# Define features and target variable
drop_columns = [
    'home_game_id', 'away_game_id', 'home_team_abv', 'away_team_abv',
    'home_home_win', 'away_home_win', 'home_home_team', 'away_away_team',
    'game_id', 'home_team', 'away_team'
]

features = combined_game_data.drop(columns=drop_columns, errors='ignore')
target = game_data['home_win']

# Scaling numerical features
numeric_features = features.select_dtypes(include=[np.number]).columns
scaler = StandardScaler()
features[numeric_features] = scaler.fit_transform(features[numeric_features])

# Split the data into training and testing sets with stratification
X_train, X_test, y_train, y_test = train_test_split(
    features, target, test_size=0.2, random_state=42, stratify=target
)

# Define cross-validation
kf = KFold(n_splits=5, shuffle=True, random_state=42)

# Hyperparameter Tuning for RandomForest
param_grid_rf = {
    'n_estimators': [50, 100],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5]
}

grid_search_rf = GridSearchCV(
    RandomForestClassifier(random_state=42), param_grid_rf,
    cv=kf, n_jobs=-1, scoring='accuracy'
)
grid_search_rf.fit(X_train, y_train)
best_rf = grid_search_rf.best_estimator_

# Hyperparameter Tuning for GradientBoosting
param_grid_gb = {
    'n_estimators': [50, 100],
    'learning_rate': [0.05, 0.1],
    'max_depth': [3, 5]
}

grid_search_gb = GridSearchCV(
    GradientBoostingClassifier(random_state=42), param_grid_gb,
    cv=kf, n_jobs=-1, scoring='accuracy'
)
grid_search_gb.fit(X_train, y_train)
best_gb = grid_search_gb.best_estimator_

# Advanced Models with GPU Acceleration

# XGBoost with GPU support
xgb_model = XGBClassifier(
    use_label_encoder=False,
    eval_metric='logloss',
    tree_method='gpu_hist',  # Use GPU acceleration
    gpu_id=0,                # GPU device ID
    random_state=42
)
xgb_model.fit(X_train, y_train)

# LightGBM with GPU support
lgbm_model = LGBMClassifier(
    device='cpu',             # Use GPU acceleration
    random_state=42
)
lgbm_model.fit(X_train, y_train)

# CatBoost with GPU support
cat_model = CatBoostClassifier(
    task_type='GPU',          # Use GPU acceleration
    devices='0',              # GPU device ID
    verbose=0,
    random_state=42
)
cat_model.fit(X_train, y_train)

# Ensemble Voting Classifier
ensemble = VotingClassifier(
    estimators=[
        ('rf', best_rf),
        ('gb', best_gb),
        ('xgb', xgb_model),
        ('lgbm', lgbm_model),
        ('cat', cat_model)
    ],
    voting='soft'
)
ensemble.fit(X_train, y_train)

# Stacking Classifier
estimators = [
    ('rf', best_rf),
    ('gb', best_gb),
    ('xgb', xgb_model),
    ('lgbm', lgbm_model),
    ('cat', cat_model)
]

stacking_clf = StackingClassifier(
    estimators=estimators, final_estimator=LogisticRegression()
)
stacking_clf.fit(X_train, y_train)

# Enhanced Deep Neural Network
y_train_encoded = to_categorical(y_train)
y_test_encoded = to_categorical(y_test)

input_dim = X_train.shape[1]

dnn_model = Sequential([
    Dense(64, input_dim=input_dim, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),
    Dense(32, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),
    Dense(16, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),
    Dense(2, activation='softmax')
])

dnn_model.compile(
    loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy']
)

early_stopping = EarlyStopping(
    monitor='val_loss', patience=10, restore_best_weights=True
)

# Compute class weights
class_weights = class_weight.compute_class_weight(
    'balanced', classes=np.unique(y_train), y=y_train
)
class_weights = dict(enumerate(class_weights))

dnn_model.fit(
    X_train, y_train_encoded,
    validation_split=0.2,
    epochs=100,
    batch_size=32,
    callbacks=[early_stopping],
    class_weight=class_weights,
    verbose=0
)

# Evaluate models
models = {
    'RandomForest': best_rf,
    'GradientBoosting': best_gb,
    'XGBoost': xgb_model,
    'LightGBM': lgbm_model,
    'CatBoost': cat_model,
    'Ensemble': ensemble,
    'Stacking': stacking_clf
}

# Proceed to predictions without accumulating large data structures

def forecast_team_stats(team_abv_encoded, n_recent_games=3):
    team_data = game_data[game_data['team_abv_encoded'] == team_abv_encoded]
    team_data = team_data.sort_values('game_id')  # Ensure chronological order if applicable
    recent_games = team_data.tail(n_recent_games)
    if recent_games.empty:
        return pd.Series([0] * features.shape[1], index=features.columns)
    forecasted_stats = recent_games.mean(numeric_only=True)
    # Ensure the index matches the features columns
    forecasted_stats = forecasted_stats.reindex(features.columns, fill_value=0)
    return forecasted_stats

# Correcting the schedule dictionary (ensure it's complete and accurate)

# Complete initialization of the schedule dictionary.
schedule = {
    "ARI": ["@BUF", "LAR", "DET", "WSH", "@SF", "@GB", "LAC", "@MIA", "CHI", "NYJ", "BYE", "@SEA", "@MIN", "SEA", "NE", "@CAR", "@LAR", "SF"],
    "ATL": ["PIT", "@PHI", "KC", "NO", "TB", "@CAR", "SEA", "@TB", "DAL", "@NO", "@DEN", "BYE", "LAC", "@MIN", "@LV", "NYG", "@WSH", "CAR"],
    "BAL": ["@KC", "LV", "@DAL", "BUF", "@CIN", "WSH", "@TB", "@CLE", "DEN", "CIN", "@PIT", "@LAC", "PHI", "BYE", "@NYG", "PIT", "@HOU", "CLE"],
    "BUF": ["ARI", "@MIA", "JAX", "@BAL", "@HOU", "@NYJ", "TEN", "@SEA", "MIA", "@IND", "KC", "BYE", "SF", "@LAR", "@DET", "NE", "NYJ", "@NE"],
    "CAR": ["@NO", "LAC", "@LV", "CIN", "@CHI", "ATL", "@WSH", "@DEN", "NO", "NYG", "BYE", "KC", "TB", "@PHI", "DAL", "ARI", "@TB", "@ATL"],
    "CHI": ["TEN", "@HOU", "@IND", "LAR", "CAR", "JAX", "BYE", "@WSH", "@ARI", "NE", "GB", "MIN", "@DET", "@SF", "@MIN", "DET", "SEA", "@GB"],
    "CIN": ["NE", "@KC", "WSH", "@CAR", "BAL", "@NYG", "@CLE", "PHI", "LV", "@BAL", "@LAC", "BYE", "PIT", "@DAL", "@TEN", "CLE", "DEN", "@PIT"],
    "CLE": ["DAL", "@JAX", "NYG", "@LV", "@WSH", "@PHI", "CIN", "BAL", "LAC", "BYE", "@NO", "PIT", "@DEN", "@PIT", "KC", "@CIN", "MIA", "@BAL"],
    "DAL": ["@CLE", "NO", "BAL", "@NYG", "@PIT", "DET", "BYE", "@SF", "@ATL", "PHI", "HOU", "@WSH", "NYG", "CIN", "@CAR", "TB", "@PHI", "WSH"],
    "DEN": ["@SEA", "PIT", "@TB", "@NYJ", "LV", "LAC", "@NO", "CAR", "@BAL", "@KC", "ATL", "@LV", "CLE", "BYE", "IND", "@LAC", "@CIN", "KC"],
    "DET": ["LAR", "TB", "@ARI", "SEA", "BYE", "@DAL", "@MIN", "TEN", "@GB", "@HOU", "JAX", "@IND", "CHI", "GB", "BUF", "@CHI", "@SF", "MIN"],
    "GB": ["@PHI", "IND", "@TEN", "MIN", "@LAR", "ARI", "HOU", "@JAX", "DET", "BYE", "@CHI", "SF", "MIA", "@DET", "@SEA", "NO", "@MIN", "CHI"],
    "HOU": ["@IND", "CHI", "@MIN", "JAX", "BUF", "@NE", "@GB", "IND", "@NYJ", "DET", "@DAL", "TEN", "@JAX", "BYE", "MIA", "@KC", "BAL", "@TEN"],
    "IND": ["HOU", "@GB", "CHI", "PIT", "@JAX", "@TEN", "MIA", "@HOU", "@MIN", "BUF", "@NYJ", "DET", "@NE", "BYE", "@DEN", "TEN", "@NYG", "JAX"],
    "JAX": ["@MIA", "CLE", "@BUF", "@HOU", "IND", "@CHI", "NE", "GB", "@PHI", "MIN", "@DET", "BYE", "HOU", "@TEN", "NYJ", "@LV", "TEN", "@IND"],
    "KC": ["BAL", "CIN", "@ATL", "@LAC", "NO", "BYE", "@SF", "@LV", "TB", "DEN", "@BUF", "@CAR", "LV", "LAC", "@CLE", "HOU", "@PIT", "@DEN"],
    "LV": ["@LAC", "@BAL", "CAR", "CLE", "@DEN", "PIT", "@LAR", "KC", "@CIN", "BYE", "@MIA", "DEN", "@KC", "@TB", "ATL", "JAX", "@NO", "LAC"],
    "LAR": ["@DET", "@ARI", "SF", "@CHI", "GB", "BYE", "LV", "MIN", "@SEA", "MIA", "@NE", "PHI", "@NO", "BUF", "@SF", "@NYJ", "ARI", "SEA"],
    "LAC": ["LV", "@CAR", "@PIT", "KC", "BYE", "@DEN", "@ARI", "NO", "@CLE", "TEN", "CIN", "BAL", "@ATL", "@KC", "TB", "DEN", "@NE", "@LV"],
    "MIA": ["JAX", "BUF", "@SEA", "TEN", "@NE", "BYE", "@IND", "ARI", "@BUF", "@LAR", "LV", "NE", "@GB", "NYJ", "@HOU", "SF", "@CLE", "@NYJ"],
    "MIN": ["@NYG", "SF", "HOU", "@GB", "NYJ", "BYE", "DET", "@LAR", "IND", "@JAX", "@TEN", "@CHI", "ARI", "ATL", "CHI", "@SEA", "GB", "@DET"],
    "NE": ["@CIN", "SEA", "@NYJ", "@SF", "MIA", "HOU", "@JAX", "NYJ", "@TEN", "@CHI", "LAR", "@MIA", "IND", "BYE", "@ARI", "@BUF", "LAC", "BUF"],
    "NO": ["CAR", "@DAL", "PHI", "@ATL", "@KC", "TB", "DEN", "@LAC", "@CAR", "ATL", "CLE", "BYE", "LAR", "@NYG", "WSH", "@GB", "LV", "@TB"],
    "NYG": ["MIN", "@WSH", "@CLE", "DAL", "@SEA", "CIN", "PHI", "@PIT", "WSH", "@CAR", "BYE", "TB", "@DAL", "NO", "BAL", "@ATL", "IND", "@PHI"],
    "NYJ": ["@SF", "@TEN", "NE", "DEN", "@MIN", "BUF", "@PIT", "@NE", "HOU", "@ARI", "IND", "BYE", "SEA", "@MIA", "@JAX", "LAR", "@BUF", "MIA"],
    "PHI": ["GB", "ATL", "@NO", "@TB", "BYE", "CLE", "@NYG", "@CIN", "JAX", "@DAL", "WSH", "@LAR", "@BAL", "CAR", "PIT", "@WSH", "DAL", "NYG"],
    "PIT": ["@ATL", "@DEN", "LAC", "@IND", "DAL", "@LV", "NYJ", "NYG", "BYE", "@WSH", "BAL", "@CLE", "@CIN", "CLE", "@PHI", "@BAL", "KC", "CIN"],
    "SF": ["NYJ", "@MIN", "@LAR", "NE", "ARI", "@SEA", "KC", "DAL", "BYE", "@TB", "SEA", "@GB", "@BUF", "CHI", "LAR", "@MIA", "DET", "@ARI"],
    "SEA": ["DEN", "@NE", "MIA", "@DET", "NYG", "SF", "@ATL", "BUF", "LAR", "BYE", "@SF", "ARI", "@NYJ", "@ARI", "GB", "MIN", "@CHI", "@LAR"],
    "TB": ["WSH", "@DET", "DEN", "PHI", "@ATL", "@NO", "BAL", "ATL", "@KC", "SF", "BYE", "@NYG", "@CAR", "LV", "@LAC", "@DAL", "CAR", "NO"],
    "TEN": ["@CHI", "NYJ", "GB", "@MIA", "BYE", "IND", "@BUF", "@DET", "NE", "@LAC", "MIN", "@HOU", "@WSH", "JAX", "CIN", "@IND", "@JAX", "HOU"],
    "WSH": ["@TB", "NYG", "@CIN", "@ARI", "CLE", "@BAL", "CAR", "CHI", "@NYG", "PIT", "@PHI", "DAL", "TEN", "BYE", "@NO", "PHI", "ATL", "@DAL"]
}

# Iterate over each week (1 to 18)
for week in range(1, 19):
    processed_games = set()  # Track processed games to avoid duplicates

    # Open a CSV file to append predictions
    with open(f'predictions_week_{week}.csv', 'w') as f:
        # Write the header
        f.write(','.join([
            'home_team', 'away_team',
            'RandomForest_pred', 'RandomForest_conf',
            'GradientBoosting_pred', 'GradientBoosting_conf',
            'XGBoost_pred', 'XGBoost_conf',
            'LightGBM_pred', 'LightGBM_conf',
            'CatBoost_pred', 'CatBoost_conf',
            'DNN_pred', 'DNN_conf',
            'consensus_pick', 'consensus_confidence',
            'predicted_winner'
        ]) + '\n')

        # Collect matchups for the current week
        weekly_games = []
        for team, opponents in schedule.items():
            if week - 1 >= len(opponents):
                continue  # Skip if the week exceeds the schedule length
            opponent = opponents[week - 1]  # week is 1-indexed, list is 0-indexed
            if opponent != "BYE":
                if '@' in opponent:
                    home_team = opponent[1:]  # Remove '@' to get the home team
                    away_team = team
                else:
                    home_team = team
                    away_team = opponent

                # Add the game as a tuple in sorted order to avoid duplicates
                game_identifier = tuple(sorted([home_team, away_team]))
                if game_identifier not in processed_games:
                    weekly_games.append((home_team, away_team))
                    processed_games.add(game_identifier)

        # Generate predictions for each game in the week
        for home_team, away_team in weekly_games:
            try:
                home_team_encoded = label_encoder.transform([home_team])[0]
                away_team_encoded = label_encoder.transform([away_team])[0]
            except ValueError:
                print(f"Team not found in label encoder: {home_team} or {away_team}")
                continue

            # Forecast stats for each team
            home_team_stats = forecast_team_stats(home_team_encoded)
            away_team_stats = forecast_team_stats(away_team_encoded)

            if home_team_stats.empty or away_team_stats.empty:
                continue

            # Combine stats for prediction
            combined_stats = home_team_stats.add_prefix('home_').append(
                away_team_stats.add_prefix('away_')
            )

            # Ensure the combined_stats Series matches the features
            combined_stats = combined_stats.reindex(features.columns, fill_value=0)
            game_features = combined_stats.to_frame().T

            # Scale numerical features
            game_features[numeric_features] = scaler.transform(game_features[numeric_features])

            # Predict using all models
            game_predictions = {}
            model_confidences = []
            for model_name, model in models.items():
                prediction = model.predict(game_features)
                if hasattr(model, "predict_proba"):
                    confidence = model.predict_proba(game_features).max()
                else:
                    confidence = 1.0  # Assign full confidence if predict_proba is not available
                game_predictions[model_name] = (prediction[0], confidence)
                model_confidences.append((prediction[0], confidence))

            # Predict with the Deep Neural Network
            prediction_dnn = dnn_model.predict(game_features)
            dnn_pred = np.argmax(prediction_dnn)
            dnn_confidence = prediction_dnn.max()
            game_predictions['DNN'] = (dnn_pred, dnn_confidence)
            model_confidences.append((dnn_pred, dnn_confidence))

            # Determine consensus prediction
            consensus_pick = max(set([p[0] for p in model_confidences]), key=[p[0] for p in model_confidences].count)
            consensus_confidences = [c for p, c in model_confidences if p == consensus_pick]
            consensus_confidence = np.mean(consensus_confidences) if consensus_confidences else 0

            # Convert numerical predictions back to team names
            def get_team_name(prediction, home_team, away_team):
                return home_team if prediction == 1 else away_team

            # Prepare the prediction data
            prediction_row = [
                home_team, away_team,
                get_team_name(game_predictions['RandomForest'][0], home_team, away_team), game_predictions['RandomForest'][1],
                get_team_name(game_predictions['GradientBoosting'][0], home_team, away_team), game_predictions['GradientBoosting'][1],
                get_team_name(game_predictions['XGBoost'][0], home_team, away_team), game_predictions['XGBoost'][1],
                get_team_name(game_predictions['LightGBM'][0], home_team, away_team), game_predictions['LightGBM'][1],
                get_team_name(game_predictions['CatBoost'][0], home_team, away_team), game_predictions['CatBoost'][1],
                get_team_name(game_predictions['DNN'][0], home_team, away_team), game_predictions['DNN'][1],
                get_team_name(consensus_pick, home_team, away_team), consensus_confidence,
                get_team_name(consensus_pick, home_team, away_team)
            ]

            # Write the prediction to the CSV file
            f.write(','.join(map(str, prediction_row)) + '\n')

            # Clean up to free memory
            del game_features
            gc.collect()

    print(f"Predictions for Week {week} saved to predictions_week_{week}.csv")
