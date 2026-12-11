from graphs.trace import collect_facts, numbers_in, untraced_numbers

FACTS = {"avg": 0.273, "pitches": [{"usage_pct": 26.3, "avg_mph": 97.3, "pitches": 865}],
         "plate_appearances": 14, "small_sample": True}


def test_facts_are_grouped_by_kind_and_booleans_skipped():
    facts = collect_facts(FACTS)
    assert facts["rate"] == {0.273} and facts["pct"] == {26.3} and facts["mph"] == {97.3}
    assert facts["count"] == {865.0, 14.0}


def test_numbers_get_a_kind_from_how_they_are_written():
    text = "In the 9th he throws the 4-Seam Fastball 26.3% of the time at 97.3 mph; hitters bat .273 in 14 PA."
    assert numbers_in(text, ["4-Seam Fastball"]) == [("26.3", "pct"), ("97.3", "mph"), (".273", "rate"),
                                                      ("14", "count")]


def test_exact_numbers_trace():
    assert untraced_numbers("Sinker 26.3% at 97.3 mph; .273 in 14 PA over 865 pitches", collect_facts(FACTS)) == []


def test_invented_rounded_or_wrong_kind_numbers_are_cut():
    facts = collect_facts(FACTS)
    assert untraced_numbers("Hits .300 off him", facts) == [".300"]          # invented
    assert untraced_numbers("Sinker at 97 mph", facts) == ["97"]              # rounded
    assert untraced_numbers("14% of the time", facts) == ["14"]               # a count written as a percent


def test_small_counts_and_exempt_season_pass():
    assert untraced_numbers("On 0-2 he goes up; 3 times in 2026", collect_facts({}), exempt={2026.0}) == []
