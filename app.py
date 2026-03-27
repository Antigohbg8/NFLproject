from flask import Flask, request, render_template
import numpy as np

app = Flask(__name__)

def calculate_weighted_average(data, decay_factor=0.7):
    # Calculate weights with exponential decay
    weights = np.array([decay_factor**i for i in range(len(data))])
    # Normalize weights to sum to 1
    weights /= weights.sum()
    return np.average(data, weights=weights)

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        # List of all stats to collect
        stats = ['score', 'allowed', 'turnovers', 'field_goals', 'passing_td', 'rushing_td', 'special_teams_td']
        
        # Collecting stats for each game
        game_stats = []
        for i in range(1, 4):  # Last 3 games
            game_data = {stat: int(request.form[f'{stat}_{i}']) for stat in stats}
            game_stats.append(game_data)

        # Project stats using Weighted Moving Average
        projections = {}
        for stat in stats:
            # Extracting stat values from all games
            stat_values = [game[stat] for game in game_stats]
            # Using WMA for projection, with more weight to recent games
            projections[f'projected_{stat}'] = round(calculate_weighted_average(stat_values), 2)

        # Render the template with projections
        return render_template('index.html', projections=projections)

    # If it's a GET request, just render the form
    return render_template('index.html')

if __name__ == "__main__":
    # Run the Flask app in debug mode for development
    app.run(debug=True)