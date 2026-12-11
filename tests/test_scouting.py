import sqlite3
from datetime import date

import pytest
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver

from data.queries import STATCAST_GLOB
from graphs.scouting import (CHECKPOINT_TYPES, BatterNote, DraftReport, LlmFlag, ScoutingRequest,
                             build_scouting_graph, compute_matchup, fetch_stats, parse_input,
                             resolve_player, run_scouting, zone_location)

needs_cache = pytest.mark.skipif(not any(STATCAST_GLOB.parent.glob("*.parquet")),
                                 reason="Statcast cache not loaded")
ALCANTARA, JUDGE = 645261, 592450


class FakeWriter:
    """Stands in for the LLM: a scripted draft with one good claim and three that must be cut."""
    name = "fake"

    def __init__(self):
        self.seen_facts = None

    def draft(self, facts):
        self.seen_facts = facts
        return DraftReport(
            headline="Alcantara vs. Judge",
            pitcher_summary=["Sinker 26.3% of the time at 97.3 mph.",          # traces: keep
                             "Throws his curveball 41% of the time."],          # 41 is invented: cut
            batter_notes=[BatterNote(batter_id=JUDGE, notes=["Hits .240 against righties.",   # keep
                                                             "Owns Alcantara for his career."]),  # llm cut
                          BatterNote(batter_id=1, notes=["Not in this lineup."])],               # cut
            game_plan=["Attack with the sinker."],
        )

    def critique(self, facts, bullets):
        return [LlmFlag(bullet_id=f"batter[{JUDGE}][1]", problem="calls 2026 data career"),
                LlmFlag(bullet_id="no-such-bullet", problem="ignored: unknown id")]


def _memory_saver():
    serde = JsonPlusSerializer(pickle_fallback=True, allowed_msgpack_modules=CHECKPOINT_TYPES)
    return SqliteSaver(sqlite3.connect(":memory:", check_same_thread=False), serde=serde)


def test_zone_locations_depend_on_batter_stance():
    # Zones are drawn from the catcher's view: zone 14 (low, first-base side) is away from a righty
    # but inside to a lefty. Gemini got this backwards until Python labeled it.
    assert zone_location(14, "R") == "down, away, off the plate"
    assert zone_location(14, "L") == "down, inside, off the plate"
    assert zone_location(1, "R") == "up, inside, in the zone"
    assert zone_location(5, "L") == "middle-middle, in the zone"
    assert zone_location(14, None) == "down, first-base side, off the plate"


@needs_cache
def test_names_resolve_without_accents_and_typos_get_suggestions():
    assert resolve_player("Jesus Sanchez") == 660821
    assert resolve_player("AARON JUDGE") == resolve_player(JUDGE) == JUDGE
    with pytest.raises(ValueError, match="Did you mean: Shohei Ohtani"):
        resolve_player("Shohei Otani")


@needs_cache
def test_facts_equal_the_tool_outputs():
    state = {"request": ScoutingRequest(pitcher="Sandy Alcantara", lineup=["Aaron Judge"])}
    state |= parse_input(state)
    state |= fetch_stats(state)
    facts = compute_matchup(state)["matchup"]
    pitcher, judge = facts["pitcher"], facts["batters"][0]
    assert sum(row["pitches"] for row in pitcher["pitch_mix"]["all"]) == 3293     # official count
    assert pitcher["pitch_mix"]["all"][0] | {} == {**pitcher["pitch_mix"]["all"][0], "type": "SI"}
    line = judge["vs_pitcher_hand"]                                                # Judge vs. RHP, official
    assert (line["plate_appearances"], line["avg"], line["obp"], line["slg"]) == (204, 0.240, 0.342, 0.497)
    assert judge["pitcher_vs_this_stance"]["plate_appearances"] == 360           # Alcantara vs. RHB
    assert judge["history_vs_pitcher"]["seasons"] in ([], [2026])


@needs_cache
def test_end_to_end_cuts_untraceable_and_flagged_claims():
    writer = FakeWriter()
    saver = _memory_saver()
    report = run_scouting("Sandy Alcantara", "Aaron Judge", writer=writer, thread_id="t1", saver=saver)

    assert report.pitcher_summary == ["Sinker 26.3% of the time at 97.3 mph."]
    assert report.batter_notes == [BatterNote(batter_id=JUDGE, notes=["Hits .240 against righties."])]
    assert report.game_plan == ["Attack with the sinker."]
    removed = {claim.bullet_id: claim.reasons for claim in report.removed_claims}
    assert set(removed) == {"pitcher_summary[1]", f"batter[{JUDGE}][1]", "batter[1][0]"}
    assert "41" in removed["pitcher_summary[1]"][0]
    assert removed[f"batter[{JUDGE}][1]"] == ["llm: calls 2026 data career"]
    # 3 of 7 claims cut (43%) drops "high" (894 PA, Judge 204 PA vs. RHP) to "medium".
    assert report.confidence == "medium" and "critic removed 43% of claims" in report.confidence_reasons

    app = build_scouting_graph(writer).compile(checkpointer=saver)
    saved = app.get_state({"configurable": {"thread_id": "t1"}}).values
    assert saved["report"] == report and len(saved["critique"]) == 3     # unknown bullet id ignored


@needs_cache
def test_early_season_replay_has_low_confidence_and_no_future_data():
    report = run_scouting(ALCANTARA, JUDGE, before=date(2026, 4, 5), writer=FakeWriter(),
                          saver=_memory_saver())
    assert report.confidence == "low" and report.before == date(2026, 4, 5)


@needs_cache
def test_writer_only_sees_computed_facts():
    writer = FakeWriter()
    run_scouting(ALCANTARA, [JUDGE, "Shohei Ohtani"], writer=writer, saver=_memory_saver())
    assert [b["name"] for b in writer.seen_facts["batters"]] == ["Aaron Judge", "Shohei Ohtani"]
    assert "stats" not in writer.seen_facts                          # no raw pitches reach the LLM
