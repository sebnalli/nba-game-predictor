import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

# Model Settings
FEATURES = ['ORTG_L10_HOME', 'DRTG_L10_HOME', 'REB_L10_HOME', 'WIN_L10_HOME', 'REST_DAYS_HOME', 'NET_L10_HOME',
            'ORTG_L10_AWAY', 'DRTG_L10_AWAY', 'REB_L10_AWAY', 'WIN_L10_AWAY', 'REST_DAYS_AWAY', 'NET_L10_AWAY','ELO_HOME', 'ELO_AWAY']
TEST_SEASON = 22025
MAX_ITER = 1000

def run_model(games):
    """Train v2.3 and return its accuracy on the test season."""
    matchups = make_matchups(games)
    X_train, X_test, y_train, y_test = split_train_test(matchups)
    scaler, model = train_model(X_train, y_train)
    
    return evaluate(scaler, model, X_test, y_test)

def make_matchups(games):
    """Split the team rows into home and away, then merge them on GAME_ID so each row holds both teams"""
    home = games[games['HOME'] == 1]
    away = games[games['HOME'] == 0]

    matchups = pd.merge(home, away, on='GAME_ID', suffixes=('_HOME', '_AWAY'))

    matchups = matchups.dropna(subset=FEATURES)
    return matchups


def split_train_test(matchups):
    """Split games into a training set and the test season."""

    # Target (y): 1 if the home team won, 0 if it lost
    y = matchups['WIN_HOME']

    # Features (X): pre-game columns the model learns from
    X = matchups[FEATURES]

    # True for games in the test season
    test_mask = matchups['SEASON_ID_HOME'] == TEST_SEASON

    # Train on 2021-22 to 2024-25, test on 2025-26
    X_train = X[~test_mask]
    y_train = y[~test_mask]

    X_test = X[test_mask]
    y_test = y[test_mask]

    return X_train, X_test, y_train, y_test

def train_model(X_train, y_train):
    """Scale the training features and fit the logistic regression on them."""

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    model = LogisticRegression(max_iter=MAX_ITER)
    model.fit(X_train_scaled , y_train)

    return scaler, model

def evaluate(scaler, model, X_test, y_test):
    """Predict the test season and return the share of games picked right."""
    X_test_scaled = scaler.transform(X_test)
    pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, pred)

    return accuracy
