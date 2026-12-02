import pandas as pd

# Elo settings
START_RATING = 1500
K = 20  # max rating change per game
SCALE = 400 # 400 points of gap (10 to 1 odds)
SEASON_KEEP = 0.75  # share of a rating kept into a new season

def add_elo(games):
    """Pair home and away games and add pre-game Elo ratings."""

    # Build matchups
    matchups = build_matchups(games)

    # latest rating per team, and each game's pre-game ratings
    elo = {}
    home_pre = []
    away_pre = []
    prev_season = None

def build_matchups(games):
    """Put each game's home and away rows side by side, in date order"""

    home = games[games['MATCHUP'].str.contains('vs.')]
    away = games[games['MATCHUP'].str.contains('@')]
    
    matchups = pd.merge(home, away, on='GAME_ID', suffixes=('_HOME', '_AWAY'))
    matchups['GAME_DATE_HOME'] = pd.to_datetime(matchups['GAME_DATE_HOME'])

    # ratings only make sense if games are replayed in date order
    matchups = matchups.sort_values(['GAME_DATE_HOME', 'GAME_ID']).reset_index(drop=True)

    return matchups

def expected_win(home_elo, away_elo):
    """Chance the home team wins, from the two ratings."""
    return 1 / (1 + 10 ** ((away_elo - home_elo) / SCALE))

def season_reset(elo):
    """Pull every rating back toward the average at the start of a season."""
    for team in elo:
        elo[team] = SEASON_KEEP * elo[team] + (1 - SEASON_KEEP) * START_RATING

