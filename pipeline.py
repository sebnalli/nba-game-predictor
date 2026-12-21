from src.pull_data import pull_all_seasons
from src.features import build_features
from src.elo import add_elo
from src.model import run_model

# file paths
GAMES_PATH = 'data/games_2021_26.csv'
FEATURES_PATH = 'data/features.csv'

def main():
    """Pull the data, build features and Elo, then train and test the model."""
    games = pull_all_seasons()
    games.to_csv(GAMES_PATH, index=False)

    games = build_features(games)
    games = add_elo(games)
    games.to_csv(FEATURES_PATH, index=False)

    accuracy = run_model(games)
    print(f"Test accuracy: {accuracy:.1%}")

    accuracy_now = run_model(games, 22026)
    print(f"2026-27 so far: {accuracy_now:.1%}")

if __name__ == "__main__":
    main()