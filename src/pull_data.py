"""Pull regular-season NBA games from the NBA Stats API (same as notebook 02)."""
import time

import pandas as pd
from nba_api.stats.endpoints import leaguegamefinder

# seasons pulled for training and testing
SEASONS = ['2021-22', '2022-23', '2023-24', '2024-25', '2025-26']
PAUSE_SECONDS = 1  # wait between API calls so the NBA API doesn't block us


def pull_season(season):
    """Return every team-game row for one season (all game types)."""
    finder = leaguegamefinder.LeagueGameFinder(season_nullable=season)
    return finder.get_data_frames()[0]


def keep_regular_season(games):
    """Keep only regular-season rows (SEASON_ID starts with 2)."""
    return games[games['SEASON_ID'].astype(str).str.startswith('2')]
