"""Pull regular-season NBA games from the NBA Stats API (same as notebook 02)."""
import time

import pandas as pd
from nba_api.stats.endpoints import leaguegamefinder

# seasons pulled for training and testing
SEASONS = ['2021-22', '2022-23', '2023-24', '2024-25', '2025-26', '2026-27']
PAUSE_SECONDS = 1  # wait between API calls so the NBA API doesn't block us


def pull_season(season):
    """Return every team-game row for one season (all game types)."""
    finder = leaguegamefinder.LeagueGameFinder(season_nullable=season)
    return finder.get_data_frames()[0]


def keep_regular_season(games):
    """Keep only regular-season rows (SEASON_ID starts with 2)."""
    return games[games['SEASON_ID'].astype(str).str.startswith('2')]

def pull_all_seasons():
    """Pull every season in SEASONS and keep regular-season games only."""
    all_seasons = []

    for season in SEASONS:
        games = pull_season(season)
        time.sleep(PAUSE_SECONDS)

        all_seasons.append(games)
        
    # stack the seasons into one table
    all_games = pd.concat(all_seasons, ignore_index=True)

    all_games = keep_regular_season(all_games)

    # tonight's games have no result yet
    all_games = all_games.dropna(subset=['WL'])

    # the API sends SEASON_ID as text, the model compares it to a number
    all_games['SEASON_ID'] = all_games['SEASON_ID'].astype(int)

    return all_games