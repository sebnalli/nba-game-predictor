# NBA Game Predictor

**Predicting NBA game winners from pre-game team form, built to be tested on the live 2026-27 season.**

![Python](https://img.shields.io/badge/Python-3.13+-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Status](https://img.shields.io/badge/status-v2.0-brightgreen)

Predicts NBA game winners **before tip-off** with **68.8% accuracy** on a full season the model never saw (1,146 games), on par with Vegas betting favourites (~68%) and 14 points better than always picking the home team. Trained on four seasons (4,600 games) using only pre-game information, with a strict time-based split so no future data leaks into training.

---

## Table of Contents
- [Results](#results)
- [How It Works](#how-it-works)
- [Elo Rating](#elo-rating)
- [Avoiding Data Leakage](#avoiding-data-leakage)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Next Steps](#next-steps)
- [Limitations](#limitations)
- [Acknowledgements](#acknowledgements)

---

## Results

Tested on the full **2025-26 regular season** (1,146 games), which the model never saw during training.

| Model | Test accuracy |
|---|---|
| Baseline: always pick the home team | 55.2% |
| **Logistic regression (v2)** | **68.8%** (95% CI ≈ ±2.7%) |
| Random forest, 12 features (v2.2, earlier 1,071-game test) | 64.7% |
| Betting markets: favourite wins ([TeamRankings 2025-26](https://betiq.teamrankings.com/nba/betting-trends/win-loss-records-as-favorite/?season=2025-2026), [OddsShark since 2021](https://www.covers.com/guides/which-sport-do-betting-underdogs-win-most-often)) | ~68% |

**Live 2026-27 season**

The same model (trained on 2021-22 to 2025-26) is also tested on the current season as games are played.

| Season | Games | Test accuracy |
|---|---|---|
| 2026-27, through Dec 21 | 353 | **63.2%** (95% CI ≈ ±5.0%) |
| 2025-26, same point in the season | 340 | 65.6% |

So far it's a little behind last season's pace, but within the margin for this many games. Home teams are winning less often this season (51.8%), and the model doesn't know about injuries. The number updates each time `pipeline.py` is run.

**Key takeaways**
- **On par with Vegas.** The 95% confidence interval is about 66.1% to 71.5%, and the betting favourite's ~68% sits inside it. The model is level with the market, and the low end of the interval is still 11 points above the home-team baseline.
- **Elo was the biggest jump.** Elo rates teams by who they beat, so a win over a strong team counts for more than a win over a weak one. Adding it took logistic regression from 64.8% to 68.8%, about 46 more games called correctly. Elo on its own already gets 68.5%.
- **A more complex model didn't help.** A tuned random forest on the original 12 features scored 64.7%, about the same as logistic regression on those features (64.8%). Better features mattered more than a fancier model.
- **No leakage.** Every feature, including Elo, is computed only from games played before the one being predicted.

---

## How It Works

```
nba_api  →  12,300 team-game rows  →  rolling features + Elo  →  one row per game  →  train / test by season  →  logistic regression
```

**1. Data:** every regular-season game from 2021-22 to 2025-26, pulled with [`nba_api`](https://github.com/swar/nba_api). Preseason, playoffs, All-Star and Cup final games are removed.

**2. Rolling features:** possessions and ratings are derived from box scores, then averaged over each team's **previous 10 games** (starting once it has played 5):

| Feature | Description |
|---|---|
| `ORTG_L10` | Offensive rating: points scored per 100 possessions |
| `DRTG_L10` | Defensive rating: points allowed per 100 possessions |
| `NET_L10` | Net rating: `ORTG_L10 − DRTG_L10` |
| `REB_L10` | Rebounds per game |
| `WIN_L10` | Win percentage |
| `REST_DAYS` | Days since the team's last game (1 = back-to-back) |

Possessions are estimated as `FGA + 0.44·FTA − OREB + TOV`. Ratings adjust for pace, so a slow team isn't mistaken for a good defence.

**3. Elo rating:** one strength number per team that goes up with wins and down with losses. Unlike win %, it weighs **who** a team beat, and every team has a rating from its first game. See [Elo Rating](#elo-rating) for details.

**4. Matchups:** home and away rows are merged on `GAME_ID`, so each game has both teams' features side by side (7 × 2 = **14 inputs**). Ten international neutral-site games have no home team and are excluded.

**5. Model:** scikit-learn `LogisticRegression` on standardized features, trained on 2021-22 to 2024-25 (4,600 games) and tested on 2025-26 (1,146 games).

---

## Elo Rating

Elo is the rating system chess uses to rank players, applied here to NBA teams. Built in `04b_elo.ipynb`: every game is replayed in date order, and each team's **pre-game** rating is saved to `features.csv` (so no leakage).

| Variable | Value | Meaning |
|---|---|---|
| Starting rating | 1500 | Every team's first rating |
| Expected win | `1 / (1 + 10^((away − home) / 400))` | A 400-point gap ≈ 10-to-1 odds |
| `K` | 20 | Rating change per game: `K × (actual − expected)` |
| Season reset | `0.75 × rating + 0.25 × 1500` | Pulls ratings toward average, since rosters change |

The expected-win formula turns the rating gap into a win chance: equal ratings give 50%, and every 400 points of gap multiplies the favourite's odds by 10. After the game, both ratings move by K times how surprising the result was (actual result, 1 or 0, minus that expected chance). Upsets move ratings more: a 1600 team beating a 1400 team gains 4.8 points, but losing to it costs 15.2.

Values follow [FiveThirtyEight's NBA Elo](https://web.archive.org/web/20240105144602/https://fivethirtyeight.com/features/how-we-calculate-nba-elo-ratings/), simplified (reset toward 1500, no home-court bonus).

On its own, "higher Elo wins" gets 67.1% of test games right. Added to the 12 rolling features, it lifts logistic regression from 64.8% to **68.8%**.

---

## Avoiding Data Leakage

A model that sees the answer in its inputs looks great and is useless. This project guards against that in three ways:

- **No same-game stats.** Rolling averages are built from `shift(1)`, so a game only sees the team's earlier games, never its own box score.
- **Season resets.** Rolling windows are grouped by team *and* season, so October doesn't average in last April.
- **Time-based split.** Train on earlier seasons, test on a later one. A random split would let the model learn from March to "predict" January.

A sorting bug caught during development (rows ordered newest-first made `shift` pull the *next* game) is documented in the features notebook.

---

## Project Structure

```
nba-game-predictor/
├── notebooks/
│   ├── 01_pull_data.ipynb      # explore one season from the API
│   ├── 02_pull_seasons.ipynb   # pull 5 seasons, keep regular season
│   ├── 03_baseline.ipynb       # home-team baseline, neutral-site games
│   ├── 04_features.ipynb       # ratings and 10-game rolling features
│   ├── 04b_elo.ipynb           # Elo ratings, added to features.csv
│   ├── 05_model.ipynb          # matchups, split, train, evaluate (v1 → v2.3)
│   ├── 06_random_forest.ipynb  # tuned random forest, feature importance (v2.2)
│   └── 07_injuries.ipynb       # official injury reports + player minutes (v3, in progress)
├── src/
│   ├── pull_data.py            # pull 6 seasons from the NBA API (2021-22 to 2026-27)
│   ├── features.py             # pre-game features (same results as 04)
│   ├── elo.py                  # Elo ratings (same results as 04b)
│   ├── injuries.py             # injury reports + player minutes for every season (v3, in progress)
│   └── model.py                # v2.3 logistic regression (same 68.8% as 05)
├── pipeline.py                 # runs everything: pull → features → Elo → model
├── data/                       # generated CSVs (gitignored)
├── requirements.txt
└── README.md
```

---

## Getting Started

**Prerequisites:** Python 3.13+

```bash
git clone https://github.com/sebnalli/nba-game-predictor.git
cd nba-game-predictor
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**Reproduce the results.** Data isn't stored in the repo, so one command pulls it and runs the whole model:

```bash
python pipeline.py
```

It pulls 6 seasons from the NBA API (about a minute), saves `data/games_2021_26.csv` and `data/features.csv`, then prints two scores: the test accuracy on 2025-26 (68.8%) and the live 2026-27 season so far.

The notebooks in `notebooks/` show each step and the earlier versions (v1, v2, the random forest). They read the CSVs that `pipeline.py` saves.

---

## Next Steps

- **Live 2026-27 predictions** for upcoming games.
- **Auto-updating:** run the pipeline daily so predictions and the season record stay current.
- **Injury data (v3, in progress):** account for missing key players using the NBA's official injury reports, taking each game's report from an hour before tip-off so nothing leaks. Injury reports for all 6 seasons (~69,500 rows, only 3 game days missing) and every player's minutes are pulled with `src/injuries.py`, and injured players are matched to their usual minutes. Next is totalling missing minutes per team, joining them onto each game, and retraining.

---

## Limitations

- **Early-season games are skipped.** The rolling features need 5 games of history, so each season's first couple of weeks (~7% of games) aren't predicted, even though Elo is available for them.
- **No injury or player data.** The model doesn't know when a star is sitting out or a team has made a trade. Elo and the rolling averages only catch up after the results change.
- **One test season.** 68.8% comes from a single season of 1,146 games, so it carries about a ±2.7% margin.

---

## Acknowledgements

- [`nba_api`](https://github.com/swar/nba_api) for access to NBA Stats data
- Possession and rating formulas follow standard basketball analytics conventions (Dean Oliver, *Basketball on Paper*)
- Elo settings (K = 20, season reset) based on [FiveThirtyEight's NBA Elo model](https://web.archive.org/web/20240105144602/https://fivethirtyeight.com/features/how-we-calculate-nba-elo-ratings/)

---

**Sebastian Nalli** · [GitHub](https://github.com/sebnalli)