"""Pull the official NBA injury report for every game, one hour before tip-off (same as notebook 07)."""
import time
from datetime import datetime, timedelta

import pandas as pd
from nbainjuries import injury

import os
from src.pull_data import SEASONS

from nba_api.stats.endpoints import leaguegamefinder

def get_tip_times(date):
    """Return the different tip-off times for games on one date."""
    # the noon report lists every game that day
    noon = datetime(date.year, date.month, date.day, 12, 0)
    report = injury.get_reportdata(noon, return_df=True)

    # reports also list tomorrow's games so keep only this date
    todays_games = report[report['Game Date'] == date.strftime('%m/%d/%Y')]
    
    return todays_games['Game Time'].unique()

def get_report_time(date, tip_time):
    """Return the report time to use for a game, one hour before tip-off."""
    hour = int(tip_time[:2])
    minute = int(tip_time[3:5])

    # report times have no AM/PM and every game is in the afternoon
    if hour != 12:
        hour = hour + 12

    tip = datetime(date.year, date.month, date.day, hour, minute)

    # return report an hour early before the game
    return tip - timedelta(hours=1)

def get_day_injuries(date):
    """Return the injury report rows for every game on one date."""
    tip_times = get_tip_times(date)

    # no games that day
    if len(tip_times) == 0:
        return pd.DataFrame()
    
    games = []

    # each tip-off time gets its own report from an hour before
    for tip_time in tip_times:
        report_time = get_report_time(date, tip_time)
        
        # some old reports were never published so fall back to the one an hour earlier
        try:
            report = injury.get_reportdata(report_time, return_df=True)
        except Exception:
            try:
                report = injury.get_reportdata(report_time - timedelta(hours=1), return_df=True)
            except Exception:
                print(f'no report for {report_time}')
                continue

        # keep only the games starting at this time today
        tip_games = report[(report['Game Date'] == date.strftime('%m/%d/%Y')) & (report['Game Time'] == tip_time)]
        games.append(tip_games)
        time.sleep(1)
        
    # stack every tip time into one table
    return pd.concat(games, ignore_index=True)

def pull_season_injuries(dates, season):
    """Pull the injury reports for every game day in one season and save them to a CSV."""
    days = []

    for date in dates:
        print(date)
        # one bad day shouldn't stop a run that takes hours
        try:
            days.append(get_day_injuries(date))
        except Exception:
            print(f'failed {date}')

    injuries = pd.concat(days, ignore_index=True)    # stack every day into one table
    injuries.to_csv(f'data/injuries_{season}.csv', index=False)    # one file per season so a crash only loses the season it was on

def pull_all_injuries():
    """Pull the injury reports for every season in SEASONS, skipping seasons already saved."""
    games = pd.read_csv('data/games_2021_26.csv')
    for season in SEASONS:
        path = f'data/injuries_{season}.csv'

        # already pulled on an earlier run
        if os.path.exists(path):
            continue

        # SEASON_ID is 2 plus the start year, so '2024-25' becomes 22024
        season_games = games[games['SEASON_ID'] == int('2' + season[:4])]

        # each date shows up once per team so keep one of each
        dates = pd.to_datetime(season_games['GAME_DATE'].unique())

        pull_season_injuries(dates, season)

def pull_season_players(season):
    """Return every player's regular-season game rows for one season."""
    finder = leaguegamefinder.LeagueGameFinder(season_nullable=season, player_or_team_abbreviation='P')
    players = finder.get_data_frames()[0]

    # season ids starting with 2 are regular season games so this drops preseason
    players = players[players['SEASON_ID'].astype(str).str.startswith('2')]

    return players

def add_min_avg10(players):
    """Add each player's average minutes over his last 10 games this season."""
    players = players.sort_values(['PLAYER_ID', 'GAME_DATE'])

    # resets every season so last year's minutes don't carry over
    players['MIN_AVG10'] = players.groupby(['PLAYER_ID', 'SEASON_ID'])['MIN'].transform(lambda x: x.rolling(10, min_periods=1).mean())

    return players

def pull_player_minutes():
    """Pull every player's games for all seasons, add their usual minutes and save them to a CSV."""
    seasons = []

    for season in SEASONS:
        seasons.append(pull_season_players(season))
        time.sleep(1)

    # stack the seasons into one table
    players = pd.concat(seasons, ignore_index=True)

    # nba_api keeps accents but the injury report doesn't so strip them to match names
    players['PLAYER_NAME'] = players['PLAYER_NAME'].str.normalize('NFKD').str.encode('ascii', errors='ignore').str.decode('ascii')

    players = add_min_avg10(players)
    players.to_csv('data/player_minutes.csv', index=False)

def flip_names(injuries):
    """Add a PLAYER_NAME column to the injury report that matches the player_minutes table."""
    # some rows have no player like teams that haven't submitted yet
    injuries = injuries.dropna(subset=['Player Name']).copy()

    name_parts = injuries['Player Name'].str.split(', ')
    injuries['PLAYER_NAME'] = name_parts.str[1] + ' ' + name_parts.str[0]

    return injuries

def min_lost(injuries, players):
    """Return each Out or Doubtful player with his usual minutes from his last game before that date."""
    missing = injuries[injuries['Current Status'].isin(['Out', 'Doubtful'])].copy()

    missing['DATE'] = pd.to_datetime(missing['Game Date'])
    players['DATE'] = pd.to_datetime(players['GAME_DATE'])

    # for each missing player, take MIN_AVG10 from his last game before that date
    missing = pd.merge_asof(
        missing.sort_values('DATE'),
        players[['PLAYER_NAME', 'DATE', 'MIN_AVG10']].sort_values('DATE'),
        on='DATE',
        by='PLAYER_NAME',             # only match the same player
        direction='backward',         # only look at earlier games
        allow_exact_matches=False,    # skip a game on the same date
    )

    return missing

if __name__ == "__main__":
    pull_all_injuries()