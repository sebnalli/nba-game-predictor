"""Pre-game Elo ratings for every team-game (same results as notebook 04b)."""
import pandas as pd

# Elo settings
START_RATING = 1500
K = 20  # max rating change per game
SCALE = 400 # 400 points of gap (10 to 1 odds)
SEASON_KEEP = 0.75  # share of a rating kept into a new season

def add_elo(games):
    """Add each team's pre-game Elo rating to games as an ELO column."""

    matchups = build_matchups(games)
    matchups = run_elo(matchups)
    return attach_elo(games, matchups)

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

def run_elo(matchups):
    """Replay every game in order and add each team's pre-game rating."""

    elo = {}
    home_pre_rtg = []
    away_pre_rtg = []
    prev_season = None

    # replay games in date order
    for _, row in matchups.iterrows():

        # a new season starts, pull ratings back toward the average
        if row['SEASON_ID_HOME'] != prev_season:
            season_reset(elo)
            prev_season = row['SEASON_ID_HOME']

        home_elo = elo.get(row['TEAM_ID_HOME'], START_RATING)
        away_elo = elo.get(row['TEAM_ID_AWAY'], START_RATING)

        # saved before the game so the result can't leak in
        home_pre_rtg.append(home_elo)
        away_pre_rtg.append(away_elo)

        # the winner gains what the loser loses, bigger when the result is a surprise
        actual = int(row['WL_HOME'] == 'W')
        change = K * (actual - expected_win(home_elo, away_elo))

        elo[row['TEAM_ID_HOME']] = home_elo + change
        elo[row['TEAM_ID_AWAY']] = away_elo - change

    # the pre-game ratings become columns the model can use
    matchups['ELO_HOME'] = home_pre_rtg
    matchups['ELO_AWAY'] = away_pre_rtg
    matchups['ELO_DIFF'] = matchups['ELO_HOME'] - matchups['ELO_AWAY']

    return matchups

def attach_elo(games, matchups):
    """Give every team row its pre-game rating as an ELO column."""
    
    # drop an old ELO column so re-runs don't create ELO_x and ELO_y
    games = games.drop(columns=['ELO'], errors='ignore')

    home_elo = matchups[['GAME_ID', 'TEAM_ID_HOME', 'ELO_HOME']]
    home_elo = home_elo.rename(columns={'TEAM_ID_HOME': 'TEAM_ID', 'ELO_HOME': 'ELO'})
    away_elo = matchups[['GAME_ID', 'TEAM_ID_AWAY', 'ELO_AWAY']]
    away_elo = away_elo.rename(columns={'TEAM_ID_AWAY': 'TEAM_ID', 'ELO_AWAY': 'ELO'})

    elo_rows = pd.concat([home_elo, away_elo])
    return pd.merge(games, elo_rows, on=['GAME_ID', 'TEAM_ID'], how='left')