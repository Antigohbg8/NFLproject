import pandas as pd
import sqlite3
import numpy as np
import gc
import warnings
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
import joblib
import tensorflow as tf
warnings.filterwarnings('ignore')


# Check for GPU and ensure TensorFlow uses it
physical_devices = tf.config.list_physical_devices('GPU')
if len(physical_devices) > 0:
    print(f'Using GPU: {physical_devices[0].name}')
    
    # Optionally, set memory growth to avoid memory bottlenecks
    for gpu in physical_devices:
        tf.config.experimental.set_memory_growth(gpu, True)
    
    # Set log level to ensure TensorFlow reports device placement
    tf.debugging.set_log_device_placement(True)
else:
    print("No GPU found. The code will run on CPU, which might be slower.")


# Import Keras modules
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

# Create directory for plots
os.makedirs('plots', exist_ok=True)

# Set up SQLite database connections
offensive_db_conn = sqlite3.connect('offensive_player_stats.db')
defensive_db_conn = sqlite3.connect('defensive_player_stats.db')

# Load game data and player stats from CSV and SQLite databases
game_data = pd.read_csv('game_data.csv')
offensive_stats = pd.read_sql_query('SELECT * FROM offensive_player_stats', offensive_db_conn)
defensive_stats = pd.read_sql_query('SELECT * FROM defensive_player_stats', defensive_db_conn)

# Close database connections
offensive_db_conn.close()
defensive_db_conn.close()

# Convert 'possession' to minutes
def convert_possession_to_minutes(possession):
    try:
        minutes = int(possession.split(':')[0]) * 60 + int(possession.split(':')[1])
    except:
        minutes = np.nan
    return minutes

game_data['possession'] = game_data['possession'].apply(convert_possession_to_minutes)

# Convert columns with 'x-y' format to percentages
def convert_to_percentage(df, column_name):
    new_col = df[column_name].str.split('-', expand=True)
    new_col = new_col.replace('', np.nan).astype(float)
    return new_col[0] / new_col[1]

columns_to_convert = [
    'penalties', 'sacksAndYardsLost', 'thirdDownEfficiency',
    'redZoneScoredAndAttempted', 'fourthDownEfficiency', 'passCompletionsAndAttempts'
]
for column in columns_to_convert:
    game_data[column] = convert_to_percentage(game_data, column)

# Handle missing and infinite values
game_data.replace([np.inf, -np.inf], np.nan, inplace=True)

# Impute missing numerical and categorical data
numeric_cols = game_data.select_dtypes(include=[np.number]).columns
categorical_cols = game_data.select_dtypes(include=['object']).columns

game_data[numeric_cols] = game_data[numeric_cols].fillna(game_data[numeric_cols].mean())
game_data[categorical_cols] = game_data[categorical_cols].fillna(game_data[categorical_cols].mode().iloc[0])

# Extract 'home_win' column (assuming it exists)
# Ensure 'home_win' is binary (0 or 1)
game_data['home_win'] = game_data['home_win'].astype(int)

# Convert 'game_date' to datetime if available
if 'game_date' in game_data.columns:
    game_data['game_date'] = pd.to_datetime(game_data['game_date'])
else:
    # If no 'game_date', use 'game_week' as the time indicator
    if 'game_week' not in game_data.columns:
        game_data['game_week'] = game_data.groupby('game_id').ngroup() // 16 + 1  # Example grouping

# Encode teams using LabelEncoder
label_encoder = LabelEncoder()
all_teams = pd.concat([game_data['team_abv']]).unique()
label_encoder.fit(all_teams)
game_data['team_abv_encoded'] = label_encoder.transform(game_data['team_abv'])

# Merge offensive and defensive stats with game_data based on game_id and team_abv
# Assuming offensive_stats and defensive_stats have 'game_id' and 'team_abv' columns
game_data = pd.merge(game_data, offensive_stats, on=['game_id', 'team_abv'], how='left')
game_data = pd.merge(game_data, defensive_stats, on=['game_id', 'team_abv'], how='left')
game_data.fillna(0, inplace=True)

# Create home and away team columns
game_data['home_team'] = game_data['game_id'].apply(lambda x: x.split('@')[1])
game_data['away_team'] = game_data['game_id'].apply(lambda x: x.split('_')[1].split('@')[0])
game_data['home_team_encoded'] = label_encoder.transform(game_data['home_team'])
game_data['away_team_encoded'] = label_encoder.transform(game_data['away_team'])

# Sort the data by team and week
game_data = game_data.sort_values(['team_abv', 'game_week'])

# List of statistics to accumulate
stats_to_accumulate = [
    'pass_yards', 'rush_yards', 'rec_yards',
    'pass_tds', 'rush_tds', 'rec_tds',
    'tackles', 'sacks', 'interceptions',
    'forced_fumbles', 'fumble_recoveries',
    'penalties', 'thirdDownEfficiency', 'fourthDownEfficiency',
    'redZoneScoredAndAttempted', 'passCompletionsAndAttempts',
    'possession'  # Add other relevant stats as needed
]

# Ensure all these stats are in the game_data
available_stats = [stat for stat in stats_to_accumulate if stat in game_data.columns]
missing_stats = [stat for stat in stats_to_accumulate if stat not in game_data.columns]
if missing_stats:
    print(f"Warning: The following stats are missing and will not be accumulated: {missing_stats}")

# Calculate cumulative statistics up to the current week for each team
for stat in available_stats:
    game_data[f'cum_{stat}'] = game_data.groupby('team_abv')[stat].transform(lambda x: x.shift().cumsum())
    # Fill NaN with zero for the first game
    game_data[f'cum_{stat}'] = game_data[f'cum_{stat}'].fillna(0)

# Prepare cumulative stats DataFrame for merging
team_cum_stats = game_data[['team_abv', 'game_week'] + [f'cum_{stat}' for stat in available_stats]]
team_cum_stats = team_cum_stats.drop_duplicates(subset=['team_abv', 'game_week'])

# Merge cumulative stats for home teams
home_team_stats = team_cum_stats.copy()
home_team_stats.columns = ['home_team_abv', 'game_week'] + [f'home_{col}' for col in home_team_stats.columns[2:]]
game_data = pd.merge(game_data, home_team_stats, left_on=['home_team', 'game_week'], right_on=['home_team_abv', 'game_week'], how='left')

# Merge cumulative stats for away teams
away_team_stats = team_cum_stats.copy()
away_team_stats.columns = ['away_team_abv', 'game_week'] + [f'away_{col}' for col in away_team_stats.columns[2:]]
game_data = pd.merge(game_data, away_team_stats, left_on=['away_team', 'game_week'], right_on=['away_team_abv', 'game_week'], how='left')

# Prepare features for modeling
features = game_data[['game_id', 'game_week', 'home_win',
                      'home_team_encoded', 'away_team_encoded'] +
                     [col for col in game_data.columns if col.startswith('home_cum_') or col.startswith('away_cum_')]]

# Drop any duplicates
features = features.drop_duplicates(subset=['game_id'])

# Handle missing values in features
features.fillna(0, inplace=True)

# Define the target variable
target = features['home_win']

# Drop columns that are not features
features.drop(columns=['game_id', 'home_win'], inplace=True)

# Ensure all features are numeric
non_numeric_cols = features.select_dtypes(include=['object']).columns
if len(non_numeric_cols) > 0:
    for col in non_numeric_cols:
        features[col] = label_encoder.fit_transform(features[col])

# Define DNN model builder
def build_dnn_model(input_shape):
    model = Sequential()
    model.add(Dense(256, input_dim=input_shape, activation='relu'))
    model.add(Dropout(0.3))
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.3))
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.3))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))

    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    return model

# Initialize models
models = {
    'XGBoost':  xgb.XGBClassifier(
    n_estimators=1000, 
    max_depth=16, 
    learning_rate=0.01, 
    random_state=42, 
    use_label_encoder=False, 
    eval_metric='logloss',
    tree_method='gpu_hist',  # Enable GPU
    predictor='gpu_predictor'  # Use GPU for predictions
),
    'CatBoost': CatBoostClassifier(
    iterations=1000, 
    depth=16, 
    learning_rate=0.01, 
    verbose=0, 
    random_state=42,
    task_type='GPU',  # Enable GPU
    devices='0'  # Specify GPU device, '0' is the default GPU
),
    'DNN': None  # Will be initialized during backtesting
}

def backtest_models(features_df, target, models):
    import matplotlib.pyplot as plt
    backtest_results = []
    weeks = sorted(features_df['game_week'].unique())
    start_week = min(weeks) + 1  # Start from week 2 since we need past data

    for week in weeks:
        if week < start_week:
            continue
        print(f"\nBacktesting for Week {week}")

        # Train on data before the current week
        train_indices = features_df['game_week'] < week
        test_indices = features_df['game_week'] == week

        X_train = features_df[train_indices].drop(columns=['game_week'])
        y_train = target[train_indices]

        X_test = features_df[test_indices].drop(columns=['game_week'])
        y_test = target[test_indices]

        if X_test.empty:
            print(f"No data for Week {week}, skipping.")
            continue

        # Scale the features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Save the scaler for the last week
        if week == weeks[-1]:
            joblib.dump(scaler, f'scaler_week_{week}.pkl')

        # Initialize results dictionary for the current week
        week_results = {'week': week}

        # Build the DNN model for this week
        if 'DNN' in models:
            input_shape = X_train_scaled.shape[1]
            dnn_model = build_dnn_model(input_shape)
            models['DNN'] = dnn_model

        for model_name, model in models.items():
            print(f"Training model: {model_name}")
            from sklearn.base import clone

            if model_name == 'DNN':
                early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
                # Train the DNN model and capture the history
                history = model.fit(X_train_scaled, y_train, epochs=100, batch_size=32, validation_split=0.2,
                                    callbacks=[early_stop], verbose=0)
                y_pred_prob = model.predict(X_test_scaled)
                y_pred = (y_pred_prob > 0.5).astype(int).flatten()
                accuracy = accuracy_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred)
                auc = roc_auc_score(y_test, y_pred_prob)

                # Save the model
                model.save(f'DNN_week_{week}.h5')

                # Plot training statistics
                plt.figure()
                plt.plot(history.history['loss'], label='Train Loss')
                plt.plot(history.history['val_loss'], label='Val Loss')
                plt.title(f'DNN Loss Curve - Week {week}')
                plt.ylabel('Loss')
                plt.xlabel('Epoch')
                plt.legend()
                plt.savefig(f'plots/DNN_loss_curve_week_{week}.png')
                plt.close()

                plt.figure()
                plt.plot(history.history['accuracy'], label='Train Accuracy')
                plt.plot(history.history['val_accuracy'], label='Val Accuracy')
                plt.title(f'DNN Accuracy Curve - Week {week}')
                plt.ylabel('Accuracy')
                plt.xlabel('Epoch')
                plt.legend()
                plt.savefig(f'plots/DNN_accuracy_curve_week_{week}.png')
                plt.close()

                # Feature importance using permutation importance (optional)

            else:
                model_clone = clone(model)
                # For XGBoost and CatBoost, set up evaluation sets
                if model_name == 'XGBoost':
                    eval_set = [(X_train_scaled, y_train), (X_test_scaled, y_test)]
                    model_clone.fit(X_train_scaled, y_train, eval_set=eval_set, verbose=False)
                    # Retrieve performance metrics
                    results = model_clone.evals_result()
                    epochs = len(results['validation_0']['logloss'])
                    # Plot training and validation log loss
                    x_axis = range(0, epochs)
                    plt.figure()
                    plt.plot(x_axis, results['validation_0']['logloss'], label='Train')
                    plt.plot(x_axis, results['validation_1']['logloss'], label='Test')
                    plt.title(f'XGBoost Log Loss - Week {week}')
                    plt.ylabel('Log Loss')
                    plt.xlabel('Epoch')
                    plt.legend()
                    plt.savefig(f'plots/XGBoost_logloss_week_{week}.png')
                    plt.close()

                    # Plot feature importance
                    xgb.plot_importance(model_clone, max_num_features=10)
                    plt.title(f'XGBoost Feature Importance - Week {week}')
                    plt.tight_layout()
                    plt.savefig(f'plots/XGBoost_feature_importance_week_{week}.png')
                    plt.close()

                elif model_name == 'CatBoost':
                    eval_pool = Pool(X_test_scaled, y_test)
                    model_clone.fit(X_train_scaled, y_train, eval_set=eval_pool, use_best_model=False, verbose=False)
                    # Retrieve performance metrics
                    metrics = model_clone.get_evals_result()
                    epochs = len(metrics['learn']['Logloss'])
                    # Plot training and validation log loss
                    x_axis = range(0, epochs)
                    plt.figure()
                    plt.plot(x_axis, metrics['learn']['Logloss'], label='Train')
                    plt.plot(x_axis, metrics['validation']['Logloss'], label='Validation')
                    plt.title(f'CatBoost Log Loss - Week {week}')
                    plt.ylabel('Log Loss')
                    plt.xlabel('Epoch')
                    plt.legend()
                    plt.savefig(f'plots/CatBoost_logloss_week_{week}.png')
                    plt.close()

                    # Plot feature importance
                    feature_importances = model_clone.get_feature_importance(prettified=True)
                    fi_df = pd.DataFrame(feature_importances, columns=['Feature', 'Importance'])
                    fi_df = fi_df.sort_values(by='Importance', ascending=False).head(10)
                    fi_df.plot(kind='barh', x='Feature', y='Importance', legend=False)
                    plt.title(f'CatBoost Feature Importance - Week {week}')
                    plt.gca().invert_yaxis()
                    plt.tight_layout()
                    plt.savefig(f'plots/CatBoost_feature_importance_week_{week}.png')
                    plt.close()

                # Make predictions
                y_pred_prob = model_clone.predict_proba(X_test_scaled)[:, 1]
                y_pred = model_clone.predict(X_test_scaled)
                accuracy = accuracy_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred)
                auc = roc_auc_score(y_test, y_pred_prob)

                # Save the model
                joblib.dump(model_clone, f'{model_name}_week_{week}.joblib')

            week_results[f'{model_name}_accuracy'] = accuracy
            week_results[f'{model_name}_f1'] = f1
            week_results[f'{model_name}_auc'] = auc

        backtest_results.append(week_results)
        gc.collect()

    return pd.DataFrame(backtest_results)

# Perform backtesting
backtest_results = backtest_models(features, target, models)
print("\nBacktesting Results:")
print(backtest_results)
backtest_results.to_csv('backtesting_results.csv', index=False)

# Prediction for new weekly games
def predict_weekly_outcomes(weekly_games, models, label_encoder, features_columns, scaler):
    """Predict the outcome of weekly games using the trained models."""
    predictions = pd.DataFrame(columns=['home_team', 'away_team', 'XGBoost', 'CatBoost', 'DNN'])

    # Load the latest models (from the last week)
    latest_week = backtest_results['week'].max()
    xgb_model = joblib.load(f'XGBoost_week_{latest_week}.joblib')
    cat_model = joblib.load(f'CatBoost_week_{latest_week}.joblib')
    dnn_model = load_model(f'DNN_week_{latest_week}.h5')

    for home_team, away_team in weekly_games:
        # Encode teams
        home_team_encoded = label_encoder.transform([home_team])[0]
        away_team_encoded = label_encoder.transform([away_team])[0]

        # Get cumulative stats for home and away teams up to the latest week
        home_team_stats = game_data[(game_data['team_abv'] == home_team) & (game_data['game_week'] == latest_week)].iloc[0]
        away_team_stats = game_data[(game_data['team_abv'] == away_team) & (game_data['game_week'] == latest_week)].iloc[0]

        # Extract cumulative stats
        home_features = home_team_stats[[col for col in home_team_stats.index if col.startswith('home_cum_')]]
        away_features = away_team_stats[[col for col in away_team_stats.index if col.startswith('away_cum_')]]

        # Since the columns are prefixed with 'home_' and 'away_', we need to rename them appropriately
        # (In this case, they are already correctly prefixed)

        # Combine features
        X_test = pd.concat([home_features, away_features], axis=0).to_frame().T

        # Add team encodings
        X_test['home_team_encoded'] = home_team_encoded
        X_test['away_team_encoded'] = away_team_encoded

        # Ensure all features are in the same order as during training
        X_test = X_test[features_columns.drop('game_week')]

        # Scale features using the scaler from the last week of backtesting
        X_test_scaled = scaler.transform(X_test)

        game_prediction = {'home_team': home_team, 'away_team': away_team}

        # Predict with XGBoost
        game_prediction['XGBoost'] = xgb_model.predict(X_test_scaled)[0]

        # Predict with CatBoost
        game_prediction['CatBoost'] = cat_model.predict(X_test_scaled)[0]

        # Predict with DNN
        dnn_pred = dnn_model.predict(X_test_scaled)
        game_prediction['DNN'] = int((dnn_pred > 0.5).astype(int)[0][0])

        # Append prediction to DataFrame
        predictions = pd.concat([predictions, pd.DataFrame([game_prediction])], ignore_index=True)

    return predictions

# Assume we have a list of upcoming games
weekly_games = [
    ('ATL', 'TB'), ('MIN', 'NYJ'), ('CIN', 'BAL'), ('HOU', 'BUF'), 
    ('CHI', 'CAR'), ('WSH', 'CLE'), ('JAX', 'IND'), ('DEN', 'LV'), 
    ('NE', 'MIA'), ('SF', 'ARI'), ('LAR', 'GB'), ('SEA', 'NYG'), 
    ('PIT', 'DAL'), ('KC', 'NO')    
]

# Load the scaler
latest_week = backtest_results['week'].max()
scaler = joblib.load(f'scaler_week_{latest_week}.pkl')

# Now, predict the weekly outcomes
predictions = predict_weekly_outcomes(weekly_games, models, label_encoder, features.columns, scaler)
print("\nPredictions for Weekly Games:")
print(predictions)
