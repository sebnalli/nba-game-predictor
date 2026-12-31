"""Pull the official NBA injury report for every game, one hour before tip-off (same as notebook 07)."""
import time
from datetime import datetime, timedelta

import pandas as pd
from nbainjuries import injury

import os
from src.pull_data import SEASONS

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

if __name__ == "__main__":
    pull_all_injuries()