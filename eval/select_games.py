"""Pick the eval set (a fixed random sample of played games) and pull their play-by-play feeds.

Usage: python -m eval.select_games            # 100 games from 2026
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from data.mlb_api import pull_game_feed
from data.queries import get_schedule

EVAL_GAMES = Path(__file__).parent / "eval_games.json"
SEED = 2026


def select_games(season: int, count: int) -> list[dict]:
    """A reproducible sample: the same seed always picks the same games, in date order."""
    games = get_schedule(season, game_types=("R",)).sample(count, random_state=SEED)
    games = games.sort_values(["official_date", "game_pk"])
    return [{"game_pk": int(g.game_pk), "date": g.official_date.date().isoformat(),
             "away_team": g.away_team, "home_team": g.home_team} for g in games.itertuples()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Select eval games and pull their feeds.")
    parser.add_argument("--season", type=int, default=2026)
    parser.add_argument("--count", type=int, default=100)
    args = parser.parse_args()

    games = select_games(args.season, args.count)
    EVAL_GAMES.write_text(json.dumps({"season": args.season, "seed": SEED, "games": games}, indent=1) + "\n")
    print(f"wrote {len(games)} games to {EVAL_GAMES}")
    for game in games:
        pull_game_feed(game["game_pk"])
