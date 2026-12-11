"""Scouting subgraph: parse_input -> fetch_stats -> compute_matchup -> draft_report -> critic -> finalize.

Python computes every number (Week 2 tools); the LLM only writes and fact-checks prose about them.
"""
from __future__ import annotations

import argparse
import difflib
import json
import sqlite3
import unicodedata
import uuid
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Protocol, TypedDict

import pandas as pd
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from data.queries import (DATA_ROOT, get_batter_pitches, get_matchup_pitches, get_pitcher_pitches,
                          get_players)
from graphs.trace import collect_facts, untraced_numbers
from tools.matchup import compute_matchup as compute_matchup_history
from tools.pitch_mix import compute_pitch_mix
from tools.splits import compute_platoon_splits, compute_stat_line
from tools.zones import compute_zone_tendencies

DEFAULT_SEASON = 2026
CHECKPOINTS = DATA_ROOT / "checkpoints.sqlite"
MIN_ZONE_PITCHES = 40                 # zone cells with fewer pitches are too noisy to report
HIGH_CONFIDENCE = (300, 100)          # (pitcher PA, every batter's PA vs. this pitcher's hand)
MEDIUM_CONFIDENCE = (100, 30)
MAX_CUT_SHARE = 0.25                  # cutting more than this share of bullets lowers confidence


# ---------------------------------------------------------------- typed inputs and outputs

class ScoutingRequest(BaseModel):
    pitcher: int | str
    lineup: list[int | str] = Field(min_length=1, max_length=9)
    season: int = DEFAULT_SEASON
    before: date | None = None


class BatterNote(BaseModel):
    batter_id: int
    notes: list[str]


class DraftReport(BaseModel):
    """What the LLM writes. Every list item is one claim the critic can keep or cut."""
    headline: str
    pitcher_summary: list[str]
    batter_notes: list[BatterNote]
    game_plan: list[str]


class ClaimFlag(BaseModel):
    bullet_id: str
    problem: str
    source: Literal["trace", "llm"]


class LlmFlag(BaseModel):
    bullet_id: str
    problem: str


class LlmCritique(BaseModel):
    flags: list[LlmFlag]


class LineupEntry(BaseModel):
    batter_id: int
    name: str
    bats: str


class RemovedClaim(BaseModel):
    bullet_id: str
    text: str
    reasons: list[str]


class ScoutingReport(BaseModel):
    pitcher_id: int
    pitcher_name: str
    season: int
    before: date | None
    lineup: list[LineupEntry]
    headline: str
    pitcher_summary: list[str]
    batter_notes: list[BatterNote]
    game_plan: list[str]
    confidence: Literal["high", "medium", "low"]
    confidence_reasons: list[str]
    removed_claims: list[RemovedClaim]
    model: str


class ScoutingState(TypedDict, total=False):
    request: ScoutingRequest
    pitcher_id: int
    lineup: list[int]
    stats: dict[str, Any]
    matchup: dict[str, Any]
    draft: DraftReport
    critique: list[ClaimFlag]
    report: ScoutingReport


class ReportWriter(Protocol):
    """Anything that can draft and fact-check a report: the real LLM, or a fake in tests."""
    name: str

    def draft(self, facts: dict) -> DraftReport: ...

    def critique(self, facts: dict, bullets: dict[str, str]) -> list[LlmFlag]: ...


# ---------------------------------------------------------------- node 1: parse_input

def _normalize(name: str) -> str:
    """'Jesús Sánchez' -> 'jesus sanchez', so typing without accents still matches."""
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return " ".join(plain.lower().replace(".", "").split())


@lru_cache(maxsize=1)
def _players() -> pd.DataFrame:
    players = get_players().copy()
    players["key"] = players["full_name"].map(_normalize)
    return players


def resolve_player(who: int | str) -> int:
    """A player ID from an ID or a name. Raises a clear error for unknown or ambiguous names."""
    players = _players()
    if isinstance(who, int) or str(who).isdigit():
        player_id = int(who)
        if player_id not in set(players["player_id"]):
            raise ValueError(f"No player with ID {player_id} in the cache.")
        return player_id
    matches = players[players["key"] == _normalize(who)]
    if len(matches) == 1:
        return int(matches["player_id"].iloc[0])
    if len(matches) > 1:
        options = ", ".join(f"{r.full_name} ({r.player_id}, {r.position})" for r in matches.itertuples())
        raise ValueError(f"'{who}' is ambiguous. Use an ID: {options}")
    close = difflib.get_close_matches(_normalize(who), players["key"].tolist(), n=3, cutoff=0.75)
    hint = players[players["key"].isin(close)]["full_name"].tolist()
    raise ValueError(f"No player named '{who}'." + (f" Did you mean: {', '.join(hint)}?" if hint else ""))


def _player(player_id: int) -> pd.Series:
    return _players().set_index("player_id").loc[player_id]


def parse_input(state: ScoutingState) -> dict:
    request = state["request"]
    return {"pitcher_id": resolve_player(request.pitcher),
            "lineup": [resolve_player(batter) for batter in request.lineup]}


# ---------------------------------------------------------------- node 2: fetch_stats

def fetch_stats(state: ScoutingState) -> dict:
    request, pitcher_id = state["request"], state["pitcher_id"]
    pitcher = get_pitcher_pitches(pitcher_id, request.season, before=request.before)
    if pitcher.empty:
        raise ValueError(f"{_player(pitcher_id).full_name} has no pitches in {request.season} "
                         f"before {request.before or 'season end'}.")
    return {"stats": {
        "pitcher": pitcher,
        "batters": {b: get_batter_pitches(b, request.season, before=request.before) for b in state["lineup"]},
        "matchups": {b: get_matchup_pitches(pitcher_id, b, before=request.before) for b in state["lineup"]},
    }}


# ---------------------------------------------------------------- node 3: compute_matchup

def _pitch_rows(mix) -> list[dict]:
    return [{"pitch": p.pitch_name, "type": p.pitch_type, "usage_pct": p.usage_pct,
             "avg_mph": p.avg_velocity, "max_mph": p.max_velocity, "pitches": p.pitches}
            for p in mix.pitches]


def _zone_summary(profile) -> dict:
    return {"pitches": profile.pitches, "zone_pct": profile.zone_pct, "swing_pct": profile.swing_pct,
            "whiff_pct": profile.whiff_pct, "chase_pct": profile.chase_pct}


def zone_location(zone: int, stance: str | None) -> str:
    """Where a Statcast zone is, in words. Zones are drawn from the catcher's view, so 'inside'
    depends on the batter: the third-base side is inside to a righty and away from a lefty."""
    height = {1: "up", 2: "up", 3: "up", 4: "middle", 5: "middle", 6: "middle",
              7: "down", 8: "down", 9: "down", 11: "up", 12: "up", 13: "down", 14: "down"}[zone]
    third_base_side = zone in (1, 4, 7, 11, 13)
    if zone in (2, 5, 8):
        side = "middle"
    elif stance is None:
        side = "third-base side" if third_base_side else "first-base side"
    else:
        side = "inside" if third_base_side == (stance == "R") else "away"
    where = "middle-middle" if zone == 5 else f"{height}, {side}"
    return where + (", off the plate" if zone >= 11 else ", in the zone")


def _zone_cells(profile, stance: str | None = None) -> list[dict]:
    return [{**cell.model_dump(), "location": zone_location(cell.zone, stance)}
            for cell in profile.zones if cell.pitches >= MIN_ZONE_PITCHES]


def _batter_facts(batter_id: int, pitcher_id: int, throws: str, pitcher_splits, stats: dict,
                  season: int) -> dict:
    player = _player(batter_id)
    pitches = stats["batters"][batter_id]
    stance = ("L" if throws == "R" else "R") if player.bat_side == "S" else player.bat_side
    splits = compute_platoon_splits(pitches, batter_id, "batter", season)
    zones = compute_zone_tendencies(pitches, batter_id, "batter", season).overall
    history = compute_matchup_history(stats["matchups"][batter_id], pitcher_id, batter_id)
    return {
        "id": batter_id,
        "name": player.full_name,
        "bats": player.bat_side,
        "stance_vs_this_pitcher": stance,
        "season_line": compute_stat_line(pitches).model_dump(),
        "vs_pitcher_hand": (splits.vs_left if throws == "L" else splits.vs_right).model_dump(),
        "pitcher_vs_this_stance": (pitcher_splits.vs_left if stance == "L"
                                   else pitcher_splits.vs_right).model_dump(),
        "zones": {**_zone_summary(zones), "cells": _zone_cells(zones, stance)},
        "history_vs_pitcher": {
            "seasons": history.seasons,
            "small_sample": history.small_sample,
            **history.line.model_dump(),
            "pitches_seen": history.pitches_seen,
            "pitch_counts": history.pitch_counts,
            "results": [pa.result for pa in history.plate_appearances],
        },
    }


def compute_matchup(state: ScoutingState) -> dict:
    request, stats, pitcher_id = state["request"], state["stats"], state["pitcher_id"]
    pitches = stats["pitcher"]
    pitcher = _player(pitcher_id)
    splits = compute_platoon_splits(pitches, pitcher_id, "pitcher", request.season)
    zones = compute_zone_tendencies(pitches, pitcher_id, "pitcher", request.season)
    return {"matchup": {
        "season": request.season,
        "data_through": str(request.before) if request.before else "season end",
        "pitcher": {
            "id": pitcher_id,
            "name": pitcher.full_name,
            "throws": pitcher.pitch_hand,
            "pitch_mix": {side or "all": _pitch_rows(compute_pitch_mix(pitches, pitcher_id, request.season, side))
                          for side in (None, "L", "R")},
            "vs_left": splits.vs_left.model_dump(),
            "vs_right": splits.vs_right.model_dump(),
            "zones": {**_zone_summary(zones.overall), "cells": _zone_cells(zones.overall),
                      "by_pitch": [{"type": p.pitch_type, **_zone_summary(p)} for p in zones.by_pitch_type]},
        },
        "batters": [_batter_facts(b, pitcher_id, pitcher.pitch_hand, splits, stats, request.season)
                    for b in state["lineup"]],
    }}


# ---------------------------------------------------------------- node 4: draft_report (LLM)

DRAFT_PROMPT = """You are an MLB advance scout writing a pre-game matchup report for a coaching staff.
FACTS is JSON computed by our statistics tools. Rules:
1. Use only numbers that appear in FACTS, written exactly as given with the same decimals
   (97.3 mph, not 97 mph). Never calculate, combine, round, or estimate a number: no differences,
   sums, ratios, or new percentages. Every claim is checked by a program and cut if a number differs.
2. Write avg, obp, slg, and woba like .273. Write fields ending in _pct like 26.3%.
3. history_vs_pitcher covers only the listed seasons: say "in 2026", never "career".
   If small_sample is true, say it is a small sample.
4. One short claim per bullet. Use player names and baseball terms (K%, wOBA, chase rate), never JSON
   field names like k_pct. Zones are Statcast zones: 1-9 in the strike zone, 11-14 outside.
5. Write exactly one batter_notes entry for every batter in FACTS, using that batter's id.
6. game_plan: 2-4 bullets on how this pitcher should attack this lineup, grounded in FACTS."""

CRITIC_PROMPT = """You fact-check a baseball scouting report against FACTS (JSON from our statistics tools).
Each bullet has an id. Flag a bullet only if its claim is contradicted or unsupported by FACTS, for example:
- the wrong direction (says a hitter struggles against lefties when FACTS show the opposite)
- a number attributed to the wrong player, pitch, split, or stat
- calling 2026-only history "career", or ignoring small_sample: true
Do not flag style or wording. Return an empty flags list if every bullet is supported."""


class LLMWriter:
    """The real writer: one LLM call to draft, one to critique, both with a JSON schema."""

    def __init__(self, model=None, name: str | None = None):
        from graphs.llm import get_chat_model, model_name, provider
        self.model = model or get_chat_model()
        self.name = name or f"{provider()}:{model_name()}"

    def draft(self, facts: dict) -> DraftReport:
        return self.model.with_structured_output(DraftReport).invoke(
            [("system", DRAFT_PROMPT), ("human", "FACTS:\n" + json.dumps(facts))])

    def critique(self, facts: dict, bullets: dict[str, str]) -> list[LlmFlag]:
        result = self.model.with_structured_output(LlmCritique).invoke(
            [("system", CRITIC_PROMPT),
             ("human", "FACTS:\n" + json.dumps(facts) + "\n\nBULLETS:\n" + json.dumps(bullets, indent=1))])
        return result.flags


# ---------------------------------------------------------------- node 5: critic

def bullets_of(draft: DraftReport) -> dict[str, str]:
    """Give every claim a stable ID, like 'batter[592450][1]', so it can be flagged and cut."""
    bullets = {"headline": draft.headline}
    bullets |= {f"pitcher_summary[{i}]": text for i, text in enumerate(draft.pitcher_summary)}
    for note in draft.batter_notes:
        bullets |= {f"batter[{note.batter_id}][{i}]": text for i, text in enumerate(note.notes)}
    bullets |= {f"game_plan[{i}]": text for i, text in enumerate(draft.game_plan)}
    return bullets


def trace_flags(draft: DraftReport, facts: dict) -> list[ClaimFlag]:
    """The deterministic half of the critic: every number must appear in FACTS.

    A batter's note may only use that batter's numbers plus the pitcher's; other bullets may use any.
    """
    everything = collect_facts(facts)
    per_batter = {b["id"]: collect_facts({"pitcher": facts["pitcher"], "batter": b}) for b in facts["batters"]}
    exempt = {float(facts["season"])}
    pitch_names = [row["pitch"] for rows in facts["pitcher"]["pitch_mix"].values() for row in rows]
    flags = [ClaimFlag(bullet_id=f"batter[{note.batter_id}][{i}]", source="trace",
                       problem=f"batter {note.batter_id} is not in the lineup")
             for note in draft.batter_notes if note.batter_id not in per_batter
             for i in range(len(note.notes))]
    for bullet_id, text in bullets_of(draft).items():
        batter_id = int(bullet_id.split("[")[1].rstrip("]")) if bullet_id.startswith("batter[") else None
        allowed = per_batter.get(batter_id, everything)
        missing = untraced_numbers(text, allowed, exempt, pitch_names)
        if missing:
            flags.append(ClaimFlag(bullet_id=bullet_id, source="trace",
                                   problem=f"numbers not in any tool output: {', '.join(missing)}"))
    return flags


# ---------------------------------------------------------------- node 6: finalize

def confidence_for(facts: dict, cut_share: float) -> tuple[str, list[str]]:
    """Confidence comes from sample sizes (Python), then drops a level if the critic cut a lot."""
    pitcher = facts["pitcher"]
    pitcher_pa = pitcher["vs_left"]["plate_appearances"] + pitcher["vs_right"]["plate_appearances"]
    batter_pa = {b["name"]: b["vs_pitcher_hand"]["plate_appearances"] for b in facts["batters"]}
    thinnest = min(batter_pa, key=batter_pa.get)
    reasons = [f"{pitcher['name']} faced {pitcher_pa} batters",
               f"fewest PA vs. a {pitcher['throws']}HP: {thinnest} ({batter_pa[thinnest]})"]
    levels = ["low", "medium", "high"]
    level = 0
    for rank, (min_pitcher, min_batter) in ((2, HIGH_CONFIDENCE), (1, MEDIUM_CONFIDENCE)):
        if pitcher_pa >= min_pitcher and batter_pa[thinnest] >= min_batter:
            level = rank
            break
    if cut_share > MAX_CUT_SHARE and level > 0:
        level -= 1
        reasons.append(f"critic removed {cut_share:.0%} of claims")
    return levels[level], reasons


# ---------------------------------------------------------------- the graph

def build_scouting_graph(writer: ReportWriter) -> StateGraph:
    """The uncompiled graph. The bullpen graph adds it as a subgraph; run_scouting runs it alone."""

    def draft_report(state: ScoutingState) -> dict:
        return {"draft": writer.draft(state["matchup"])}

    def critic(state: ScoutingState) -> dict:
        draft, facts = state["draft"], state["matchup"]
        bullets = bullets_of(draft)
        flags = trace_flags(draft, facts)
        flags += [ClaimFlag(bullet_id=f.bullet_id, problem=f.problem, source="llm")
                  for f in writer.critique(facts, bullets) if f.bullet_id in bullets]
        return {"critique": flags}

    def finalize(state: ScoutingState) -> dict:
        draft, facts, flags = state["draft"], state["matchup"], state["critique"]
        bullets = bullets_of(draft)
        reasons: dict[str, list[str]] = {}
        for flag in flags:
            reasons.setdefault(flag.bullet_id, []).append(f"{flag.source}: {flag.problem}")
        keep = lambda bullet_id: bullet_id not in reasons  # noqa: E731
        lineup_ids = [b["id"] for b in facts["batters"]]
        notes = {note.batter_id: note.notes for note in draft.batter_notes}
        level, why = confidence_for(facts, len(reasons) / max(len(bullets), 1))
        pitcher = facts["pitcher"]
        report = ScoutingReport(
            pitcher_id=pitcher["id"],
            pitcher_name=pitcher["name"],
            season=facts["season"],
            before=state["request"].before,
            lineup=[LineupEntry(batter_id=b["id"], name=b["name"], bats=b["bats"]) for b in facts["batters"]],
            headline=draft.headline if keep("headline") else f"{pitcher['name']} vs. {len(lineup_ids)} batters",
            pitcher_summary=[t for i, t in enumerate(draft.pitcher_summary) if keep(f"pitcher_summary[{i}]")],
            batter_notes=[BatterNote(batter_id=b, notes=[t for i, t in enumerate(notes.get(b, []))
                                                         if keep(f"batter[{b}][{i}]")])
                          for b in lineup_ids],
            game_plan=[t for i, t in enumerate(draft.game_plan) if keep(f"game_plan[{i}]")],
            confidence=level,
            confidence_reasons=why,
            removed_claims=[RemovedClaim(bullet_id=b, text=bullets[b], reasons=r)
                            for b, r in reasons.items() if b in bullets],
            model=writer.name,
        )
        return {"report": report}

    graph = StateGraph(ScoutingState)
    for name, node in [("parse_input", parse_input), ("fetch_stats", fetch_stats),
                       ("compute_matchup", compute_matchup), ("draft_report", draft_report),
                       ("critic", critic), ("finalize", finalize)]:
        graph.add_node(name, node)
    graph.add_edge(START, "parse_input")
    graph.add_edge("parse_input", "fetch_stats")
    graph.add_edge("fetch_stats", "compute_matchup")
    graph.add_edge("compute_matchup", "draft_report")
    graph.add_edge("draft_report", "critic")
    graph.add_edge("critic", "finalize")
    graph.add_edge("finalize", END)
    return graph


CHECKPOINT_TYPES = [(__name__, cls.__name__) for cls in
                    (ScoutingRequest, BatterNote, DraftReport, ClaimFlag, LineupEntry, RemovedClaim,
                     ScoutingReport)]


def checkpointer(path: Path = CHECKPOINTS) -> SqliteSaver:
    """SQLite checkpoints. pickle_fallback lets the DataFrames in `stats` be saved too."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serde = JsonPlusSerializer(pickle_fallback=True, allowed_msgpack_modules=CHECKPOINT_TYPES)
    return SqliteSaver(sqlite3.connect(path, check_same_thread=False), serde=serde)


def run_scouting(pitcher: int | str, lineup: list[int | str] | int | str, *, season: int = DEFAULT_SEASON,
                 before: date | None = None, writer: ReportWriter | None = None,
                 thread_id: str | None = None, saver: SqliteSaver | None = None) -> ScoutingReport:
    """Run the subgraph on its own, with a checkpoint per run. This is what the CLI and UI call."""
    lineup = lineup if isinstance(lineup, list) else [lineup]
    app = build_scouting_graph(writer or LLMWriter()).compile(checkpointer=saver or checkpointer())
    config = {"configurable": {"thread_id": thread_id or f"scout-{uuid.uuid4().hex[:8]}"}}
    request = ScoutingRequest(pitcher=pitcher, lineup=lineup, season=season, before=before)
    return app.invoke({"request": request}, config)["report"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scouting report: one pitcher vs. one to nine batters.")
    parser.add_argument("pitcher", help="pitcher name or ID")
    parser.add_argument("batters", nargs="+", help="batter names or IDs")
    parser.add_argument("--season", type=int, default=DEFAULT_SEASON)
    parser.add_argument("--before", type=date.fromisoformat, help="only use games before this date")
    args = parser.parse_args()
    print(run_scouting(args.pitcher, args.batters, season=args.season, before=args.before)
          .model_dump_json(indent=2))
