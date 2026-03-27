import pandas as pd
import sqlite3
import asyncio
import http.client
import json
import logging
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
import os

api_key = os.getenv("RAPIDAPI_KEY")
# Set up logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

async def load_data():
    # Load the game data CSV
    game_data = pd.read_csv('game_data.csv')
    
    # Set up the SQLite database connections
    offensive_db_conn = sqlite3.connect('offensive_player_stats.db')
    defensive_db_conn = sqlite3.connect('defensive_player_stats.db')
    
    # Load offensive player stats into a DataFrame
    offensive_stats = pd.read_sql_query('SELECT * FROM offensive_player_stats', offensive_db_conn)
    
    # Load defensive player stats into a DataFrame
    defensive_stats = pd.read_sql_query('SELECT * FROM defensive_player_stats', defensive_db_conn)
    
    # Close SQLite connections
    offensive_db_conn.close()
    defensive_db_conn.close()

    return game_data, offensive_stats, defensive_stats

def preprocess_game_data(game_data):
    # Function to convert 'HH:MM' to total minutes
    def convert_possession_to_minutes(possession_str):
        hours, minutes = map(int, possession_str.split(':'))
        return hours * 60 + minutes

    # Apply the conversion to the 'possession' column
    game_data['possession'] = game_data['possession'].apply(convert_possession_to_minutes)

    # Convert columns with 'x-y' format to percentages in the game data
    def convert_to_percentage(value_str):
        x, y = map(float, value_str.split('-'))
        return x / y if y != 0 else 0  # Avoid division by zero

    columns_to_convert = ['penalties', 'sacksAndYardsLost', 'thirdDownEfficiency', 'redZoneScoredAndAttempted', 'fourthDownEfficiency', 'passCompletionsAndAttempts']

    for column in columns_to_convert:
        game_data[column] = game_data[column].astype(str).apply(convert_to_percentage)
    
    return game_data

def prepare_features(offensive_stats, defensive_stats):
    # Prepare the data for training
    features = offensive_stats.copy()

    # Define label encoders
    label_encoder_name = LabelEncoder()
    label_encoder_team = LabelEncoder()

    # Apply label encoding
    features['long_name_encoded'] = label_encoder_name.fit_transform(features['long_name'])
    features['team_abv_encoded'] = label_encoder_team.fit_transform(features['team_abv'])

    # Define the feature columns to match training
    feature_columns = ['long_name_encoded', 'team_abv_encoded', 'pass_attempts', 'pass_completions', 'pass_yards', 'pass_tds', 'pass_ints', 'rush_attempts', 'rush_yards', 'rush_tds', 'rec_receptions', 'rec_yards', 'rec_tds', 'rec_targets']

    # Add opponent statistics columns for training
    opponent_stats_columns = [f'opponent_{col}' for col in defensive_stats.columns if col not in ['player_id', 'game_id', 'long_name', 'team_abv']]
    for stat in opponent_stats_columns:
        features[stat] = 0

    # Handle missing values by filling with zeros (if applicable)
    features.fillna(0, inplace=True)
    
    return features, feature_columns, opponent_stats_columns, label_encoder_name, label_encoder_team

async def train_models(X_train, y_train):
    models = {
        'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42),
        'GradientBoosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
        'KNeighbors': KNeighborsRegressor(n_neighbors=5),
        'DecisionTree': DecisionTreeRegressor(random_state=42),
        'LinearRegression': LinearRegression()
    }

    loop = asyncio.get_event_loop()
    tasks = [loop.run_in_executor(None, model.fit, X_train, y_train) for model in models.values()]
    await asyncio.gather(*tasks)

    return models

def calculate_model_errors(models, X_test, y_test):
    results = {}
    for model_name, model in models.items():
        y_pred = model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        results[model_name] = mse
        logging.info(f"{model_name} Mean Squared Error: {mse}")
    return results

def forecast_team_defensive_stats(team_abv, defensive_stats, n_recent_games=3):
    team_data = defensive_stats[defensive_stats['team_abv'] == team_abv]
    recent_games = team_data.tail(n_recent_games)

    # If no recent games found, return zeros for all stats (except first two)
    if recent_games.empty:
        return pd.Series(0, index=defensive_stats.columns[4:])

    forecasted_stats = recent_games.mean(numeric_only=True)
    return forecasted_stats
async def fetch_api_data():
    conn = http.client.HTTPSConnection("tank01-nfl-live-in-game-real-time-statistics-nfl.p.rapidapi.com")

    headers = {
        'x-rapidapi-key': api_key,
        'x-rapidapi-host': "tank01-nfl-live-in-game-real-time-statistics-nfl.p.rapidapi.com"
    }

    conn.request("GET", "/getNFLProjections?week=season&archiveSeason=2024&twoPointConversions=2&passYards=.04&passAttempts=-.5&passTD=4&passCompletions=1&passInterceptions=-2&pointsPerReception=1&carries=.2&rushYards=.1&rushTD=6&fumbles=-2&receivingYards=.1&receivingTD=6&targets=.1&fgMade=3&fgMissed=-1&xpMade=1&xpMissed=-1", headers=headers)

    res = conn.getresponse()
    data = res.read()

    api_data = json.loads(data.decode("utf-8"))
    return api_data

def update_player_projections(api_data, offensive_stats):
    # Navigate to the player projections within the body of the response
    player_projections = api_data.get('body', {}).get('playerProjections', {})

    logging.debug(f"Player Projections: {player_projections}")
    
    # Ensure columns exist
    offensive_stats['position'] = ''
    offensive_stats['api_avg_points'] = 0.0

    for player_id, player_data in player_projections.items():
        long_name = player_data.get('longName', '')
        fantasy_points = float(player_data.get('fantasyPoints', 0))
        pos = player_data.get('pos', '')

        # Calculate per-game average
        game_average = fantasy_points / 17

        logging.debug(f"Updating player {long_name} ({player_id}): position={pos}, game_average={game_average}")

        # Update the corresponding player row in offensive_stats by matching long_name
        mask = offensive_stats['long_name'] == long_name
        logging.debug(f"Mask: {mask}")
        offensive_stats.loc[mask, 'position'] = pos
        offensive_stats.loc[mask, 'api_avg_points'] = game_average

    return offensive_stats
def process_player_prediction(player, opponent_def_stats, models, label_encoder_name, label_encoder_team, feature_columns, opponent_stats_columns, week, opponent_abv):
    player_df = player.to_frame().T
    player_df['long_name_encoded'] = label_encoder_name.transform([player['long_name']])[0]
    player_df['team_abv_encoded'] = label_encoder_team.transform([player['team_abv']])[0]
    player_features = player_df[feature_columns].copy()

    for stat in opponent_def_stats.index:
        if f'opponent_{stat}' in opponent_stats_columns:
            player_features[f'opponent_{stat}'] = opponent_def_stats[stat]

    player_features.fillna(0, inplace=True)
    player_features = player_features.reindex(columns=feature_columns + opponent_stats_columns, fill_value=0)

    predictions = {}
    for model_name, model in models.items():
        predictions[model_name] = model.predict(player_features)[0]

    consensus_prediction = (np.mean(list(predictions.values())) * 0.5) + (player['api_avg_points'] * 0.5)
    confidence_interval = np.std(list(predictions.values())) * 1.96

    prediction_row = {
        'week': week,
        'player_id': player['player_id'],
        'player_name': player['long_name'],
        'team': player['team_abv'],
        'opponent_team': opponent_abv,
        'position': player['position'],
        'api_avg_points': player['api_avg_points'],
        'Consensus': consensus_prediction,
        'Confidence_Interval': confidence_interval
    }

    for model_name, predicted_points in predictions.items():
        prediction_row[model_name] = predicted_points

    return prediction_row

async def main():
    game_data, offensive_stats, defensive_stats = await load_data()
    game_data = preprocess_game_data(game_data)
    features, feature_columns, opponent_stats_columns, label_encoder_name, label_encoder_team = prepare_features(offensive_stats, defensive_stats)
    
    # Fetch and update player projections
    api_data = await fetch_api_data()
    offensive_stats = update_player_projections(api_data, offensive_stats)
    
    logging.debug(f"Offensive Stats after API update: {offensive_stats.head()}")
    
    # Target variable
    target = offensive_stats['fantasy_points']
    
    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(features[feature_columns + opponent_stats_columns], target, test_size=0.2, random_state=42)
    
    # Train the models
    models = await train_models(X_train, y_train)
    
    # Calculate model errors
    calculate_model_errors(models, X_test, y_test)
    
    # Define the weekly games
    weekly_games = [
        [
            ('KC', 'BAL'), ('PHI', 'GB'), ('BUF', 'ARI'), ('NO', 'CAR'), 
            ('IND', 'HOU'), ('MIA', 'JAX'), ('NYG', 'MIN'), ('CIN', 'NE'), 
            ('ATL', 'PIT'), ('CHI', 'TEN'), ('SEA', 'DEN'), ('LAC', 'LV'), 
            ('CLE', 'DAL'), ('TB', 'WSH'), ('DET', 'LAR'), ('SF', 'NYJ')
        ],
        [
            ('MIA', 'BUF'), ('JAX', 'CLE'), ('GB', 'IND'), ('BAL', 'LV'), 
            ('CAR', 'LAC'), ('DAL', 'NO'), ('WSH', 'NYG'), ('TEN', 'NYJ'), 
            ('MIN', 'SF'), ('NE', 'SEA'), ('DET', 'TB'), ('ARI', 'LAR'), 
            ('KC', 'CIN'), ('DEN', 'PIT'), ('HOU', 'CHI'), ('PHI', 'ATL')
        ],
        [
            ('NYJ', 'NE'), ('IND', 'CHI'), ('TB', 'DEN'), ('TEN', 'GB'), 
            ('MIN', 'HOU'), ('PIT', 'LAC'), ('CLE', 'NYG'), ('NO', 'PHI'), 
            ('LV', 'CAR'), ('SEA', 'MIA'), ('DAL', 'BAL'), ('ARI', 'DET'), 
            ('LAR', 'SF'), ('ATL', 'KC'), ('BUF', 'JAX'), ('CIN', 'WSH')
        ],
        [
            ('NYG', 'DAL'), ('CAR', 'CIN'), ('NYJ', 'DEN'), ('HOU', 'JAX'), 
            ('CHI', 'LAR'), ('GB', 'MIN'), ('ATL', 'NO'), ('TB', 'PHI'), 
            ('IND', 'PIT'), ('SF', 'NE'), ('ARI', 'WSH'), ('LV', 'CLE'), 
            ('LAC', 'KC'), ('BAL', 'BUF'), ('MIA', 'TEN'), ('DET', 'SEA')
        ],
        [
            ('ATL', 'TB'), ('MIN', 'NYJ'), ('CIN', 'BAL'), ('HOU', 'BUF'), 
            ('CHI', 'CAR'), ('WSH', 'CLE'), ('JAX', 'IND'), ('DEN', 'LV'), 
            ('NE', 'MIA'), ('SF', 'ARI'), ('LAR', 'GB'), ('SEA', 'NYG'), 
            ('PIT', 'DAL'), ('KC', 'NO')
        ],
        [
            ('SEA', 'SF'), ('CHI', 'JAX'), ('GB', 'ARI'), ('PHI', 'CLE'), 
            ('NE', 'HOU'), ('TEN', 'IND'), ('NO', 'TB'), ('BAL', 'WSH'), 
            ('DEN', 'LAC'), ('LV', 'PIT'), ('CAR', 'ATL'), ('DAL', 'DET'), 
            ('NYG', 'CIN'), ('NYJ', 'BUF')
        ],
        [
            ('NO', 'DEN'), ('JAX', 'NE'), ('CLE', 'CIN'), ('MIN', 'DET'), 
            ('GB', 'HOU'), ('IND', 'MIA'), ('NYG', 'PHI'), ('ATL', 'SEA'), 
            ('BUF', 'TEN'), ('WSH', 'CAR'), ('LAR', 'LV'), ('SF', 'KC'), 
            ('PIT', 'NYJ'), ('TB', 'BAL'), ('ARI', 'LAC')
        ],
        [
            ('LAR', 'MIN'), ('MIA', 'ARI'), ('TB', 'ATL'), ('CLE', 'BAL'), 
            ('WSH', 'CHI'), ('JAX', 'GB'), ('HOU', 'IND'), ('NE', 'NYJ'), 
            ('DET', 'TEN'), ('SEA', 'BUF'), ('LAC', 'NO'), ('DEN', 'CAR'), 
            ('LV', 'KC'), ('CIN', 'PHI'), ('SF', 'DAL'), ('PIT', 'NYG')
        ],
        [
            ('NYJ', 'HOU'), ('ATL', 'DAL'), ('BAL', 'DEN'), ('MIN', 'IND'), 
            ('CIN', 'LV'), ('CLE', 'LAC'), ('BUF', 'MIA'), ('TEN', 'NE'), 
            ('CAR', 'NO'), ('NYG', 'WSH'), ('ARI', 'CHI'), ('GB', 'DET'), 
            ('SEA', 'LAR'), ('PHI', 'JAX'), ('KC', 'TB')
        ],
        [
            ('BAL', 'CIN'), ('CAR', 'NYG'), ('NO', 'ATL'), ('IND', 'BUF'), 
            ('KC', 'DEN'), ('JAX', 'MIN'), ('CHI', 'NE'), ('WSH', 'PIT'), 
            ('TB', 'SF'), ('LAC', 'TEN'), ('ARI', 'NYJ'), ('DAL', 'PHI'), 
            ('HOU', 'DET'), ('LAR', 'MIA')
        ],
        [
            ('PHI', 'WSH'), ('PIT', 'BAL'), ('NO', 'CLE'), ('CHI', 'GB'), 
            ('DET', 'JAX'), ('MIA', 'LV'), ('NE', 'LAR'), ('TEN', 'MIN'), 
            ('DEN', 'ATL'), ('SF', 'SEA'), ('LAC', 'CIN'), ('BUF', 'KC'), 
            ('NYJ', 'IND'), ('DAL', 'HOU')
        ],
        [
            ('CLE', 'PIT'), ('WSH', 'DAL'), ('IND', 'DET'), ('CAR', 'KC'), 
            ('CHI', 'MIN'), ('MIA', 'NE'), ('NYG', 'TB'), ('HOU', 'TEN'), 
            ('LV', 'DEN'), ('SEA', 'ARI'), ('GB', 'SF'), ('LAR', 'PHI'), 
            ('LAC', 'BAL')
        ],
        [
            ('DET', 'CHI'), ('DAL', 'NYG'), ('GB', 'MIA'), ('KC', 'LV'), 
            ('MIN', 'ARI'), ('JAX', 'HOU'), ('NE', 'IND'), ('ATL', 'LAC'), 
            ('CIN', 'PIT'), ('NYJ', 'SEA'), ('WSH', 'TEN'), ('NO', 'LAR'), 
            ('CAR', 'TB'), ('BAL', 'PHI'), ('BUF', 'SF'), ('DEN', 'CLE')
        ],
        [
            ('DET', 'GB'), ('MIN', 'ATL'), ('PHI', 'CAR'), ('PIT', 'CLE'), 
            ('TEN', 'JAX'), ('TB', 'LV'), ('NYG', 'NO'), ('MIA', 'NYJ'), 
            ('ARI', 'SEA'), ('LAR', 'BUF'), ('SF', 'CHI'), ('KC', 'LAC'), 
            ('DAL', 'CIN')
        ],
        [
            ('SF', 'LAR'), ('NYG', 'BAL'), ('TEN', 'CIN'), ('CAR', 'DAL'), 
            ('CLE', 'KC'), ('HOU', 'MIA'), ('JAX', 'NYJ'), ('NO', 'WSH'), 
            ('DET', 'BUF'), ('DEN', 'IND'), ('ARI', 'NE'), ('PHI', 'PIT'), 
            ('LAC', 'TB'), ('SEA', 'GB'), ('MIN', 'CHI'), ('LV', 'ATL')
        ],
        [
            ('CIN', 'CLE'), ('KC', 'HOU'), ('BAL', 'PIT'), ('CAR', 'ARI'), 
            ('CHI', 'DET'), ('NYJ', 'LAR'), ('BUF', 'NE'), ('ATL', 'NYG'), 
            ('WSH', 'PHI'), ('IND', 'TEN'), ('LAC', 'DEN'), ('SEA', 'MIN'), 
            ('LV', 'JAX'), ('MIA', 'SF'), ('DAL', 'TB'), ('GB', 'NO')
        ],
        [
            ('PIT', 'KC'), ('HOU', 'BAL'), ('CHI', 'SEA'), ('CIN', 'DEN'), 
            ('LAR', 'ARI'), ('NE', 'LAC'), ('WSH', 'ATL'), ('TB', 'CAR'), 
            ('MIN', 'GB'), ('NYG', 'IND'), ('NO', 'LV'), ('BUF', 'NYJ'), 
            ('JAX', 'TEN'), ('PHI', 'DAL'), ('CLE', 'MIA'), ('SF', 'DET')
        ],
        [
            ('NE', 'BUF'), ('ATL', 'CAR'), ('GB', 'CHI'), ('PIT', 'CIN'), 
            ('BAL', 'CLE'), ('TEN', 'HOU'), ('IND', 'JAX'), ('DEN', 'KC'), 
            ('LV', 'LAC'), ('NYJ', 'MIA'), ('DET', 'MIN'), ('TB', 'NO'), 
            ('PHI', 'NYG'), ('ARI', 'SF'), ('LAR', 'SEA'), ('DAL', 'WSH')
        ]
    ]
    
    all_predictions = []

    with ThreadPoolExecutor(max_workers=100) as executor:
        for week, games in enumerate(weekly_games, start=1):
            opponent_mapping = {team: opponent for team, opponent in games}
            opponent_mapping.update({opponent: team for team, opponent in games})
            
            tasks = []
            for _, player in offensive_stats.iterrows():
                team_abv = player['team_abv']
                opponent_abv = opponent_mapping.get(team_abv)
                if opponent_abv is None:
                    # Bye week, add a row with NaN predictions
                    prediction_row = {
                        'week': week,
                        'player_id': player['player_id'],
                        'player_name': player['long_name'],
                        'team': team_abv,
                        'opponent_team': None,
                        'position': player['position'],
                        'api_avg_points': player['api_avg_points'],
                        'Consensus': np.nan,
                        'Confidence_Interval': np.nan
                    }
                    for model_name in models.keys():
                        prediction_row[model_name] = np.nan
                    all_predictions.append(prediction_row)
                    continue

                opponent_def_stats = forecast_team_defensive_stats(opponent_abv, defensive_stats)
                tasks.append(executor.submit(process_player_prediction, player, opponent_def_stats, models, label_encoder_name, label_encoder_team, feature_columns, opponent_stats_columns, week, opponent_abv))
            
            for future in as_completed(tasks):
                result = future.result()
                all_predictions.append(result)

    output_df = pd.DataFrame(all_predictions).drop_duplicates(subset=['player_id', 'week'], keep='last')
    output_df.to_csv('all_weeks_predictions.csv', index=False)
    logging.info(output_df.head())

asyncio.run(main())
