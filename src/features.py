"""Pre-game rolling features from raw box scores (same results as notebook 04)."""
import pandas as pd

# rolling feature settings
WINDOW = 10
MIN_GAMES = 5

def build_features(games):
    """Turn raw game rows into the pre-game features the model uses."""
    games = add_efficiency(games)
    games = sort_games(games)
    games = add_rolling(games)
    games = add_rest_days(games)
    games = add_home(games)
    games = add_net_rating(games)

    return games
    
def add_efficiency(games):
    """Add possessions, offensive rating, opponent points and defensive rating."""
    # Possessions
    games['POSS'] = games['FGA'] + 0.44 * games['FTA'] - games['OREB'] + games['TOV']

    # Offensive Rating
    games['ORTG'] = 100 * games['PTS'] / games['POSS']

    # Opponent Points 
    games['OPP_PTS'] = games['PTS'] - games['PLUS_MINUS']

    # Defensive Rating
    games['DRTG'] = 100 * games['OPP_PTS'] / games['POSS']

    return games

def sort_games(games):
    """Put each team's games in date order and add a WIN column."""

    games['GAME_DATE'] = pd.to_datetime(games['GAME_DATE'])
    games = games.sort_values(['TEAM_ABBREVIATION', 'GAME_DATE'])

    games['WIN'] = (games['WL'] == 'W').astype(int)

    return games

def add_rolling(games):
    """Add each team's average over its last 10 games this season."""

    # Use Previous game averages (using (shift(1)) to avoid data leakage
    # Offensive Rating (L10)
    games['PREV_ORTG'] = games.groupby(['TEAM_ABBREVIATION', 'SEASON_ID'])['ORTG'].shift(1)
    games['ORTG_L10'] = games.groupby(['TEAM_ABBREVIATION', 'SEASON_ID'])['PREV_ORTG'].transform(lambda x: x.rolling(WINDOW, min_periods=MIN_GAMES).mean())

    # Defensive Rating (L10)
    games['PREV_DRTG'] = games.groupby(['TEAM_ABBREVIATION', 'SEASON_ID'])['DRTG'].shift(1)
    games['DRTG_L10'] = games.groupby(['TEAM_ABBREVIATION', 'SEASON_ID'])['PREV_DRTG'].transform(lambda x: x.rolling(WINDOW, min_periods=MIN_GAMES).mean())

    # Rebounds (L10)
    games['PREV_REB'] = games.groupby(['TEAM_ABBREVIATION', 'SEASON_ID'])['REB'].shift(1)
    games['REB_L10'] = games.groupby(['TEAM_ABBREVIATION', 'SEASON_ID'])['PREV_REB'].transform(lambda x: x.rolling(WINDOW, min_periods=MIN_GAMES).mean())

    # Wins (L10)
    games['PREV_WIN'] = games.groupby(['TEAM_ABBREVIATION', 'SEASON_ID'])['WIN'].shift(1)
    games['WIN_L10'] = games.groupby(['TEAM_ABBREVIATION', 'SEASON_ID'])['PREV_WIN'].transform(lambda x: x.rolling(WINDOW, min_periods=MIN_GAMES).mean())

    return games

def add_rest_days(games):
    """Add days between games. 1 means a back-to-back. The first game of each season is NaN."""
    games['PREV_DATE'] = games.groupby(['TEAM_ABBREVIATION', 'SEASON_ID'])['GAME_DATE'].shift(1)
    games['REST_DAYS'] = (games['GAME_DATE'] - games['PREV_DATE']).dt.days

    return games

def add_home(games):
    """Add HOME (1 if the team played at home) and NEUTRAL (1 if neither team was home)."""
    games['HOME'] = (games['MATCHUP'].str.contains('vs.')).astype(int)
    home_ids = games[games['HOME'] == 1]['GAME_ID']

    # Neutral Site Games
    games['NEUTRAL'] = (~games['GAME_ID'].isin(home_ids)).astype(int)

    return games

def add_net_rating(games):
    """Add team net rating. ORTG_L10 minus DRTG_L10."""
    games['NET_L10'] = games['ORTG_L10'] - games['DRTG_L10']

    return games
