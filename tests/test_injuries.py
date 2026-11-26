from datetime import datetime, timezone

from propscout import config
from propscout.ingest import injuries
from propscout.ingest.injuries import candidate_urls, parse_report, team_abbr


def _row(rows, last_name):
    return next(r for r in rows if r["player_name"] and r["player_name"].startswith(last_name))


def test_parse_old_format(pdf_2022):
    report_et, rows = parse_report(pdf_2022)
    assert report_et == datetime(2022, 1, 10, 17, 30)
    assert len(rows) == 105
    r = _row(rows, "Holiday")
    assert (r["matchup"], r["team_abbr"], r["status"]) == ("MIL@CHA", "MIL", "Out")
    assert r["reason"] == "Injury/Illness - Left Ankle; Soreness"
    # teams that had not submitted yet are kept as rows without a player
    ns = [r for r in rows if r["status"] == "Not Yet Submitted"]
    assert ns and all(r["player_name"] is None for r in ns)


def test_parse_new_format_all_pages_and_wrapped_reasons(pdf_2026):
    report_et, rows = parse_report(pdf_2026)
    assert report_et == datetime(2026, 11, 25, 17, 0)
    assert len(rows) == 78 and len({r["matchup"] for r in rows}) == 9  # pages 2-5 have no header
    # reason wrapped above and below the player line is reattached in order
    r = _row(rows, "Hukporti")
    assert r["reason"] == "Injury/Illness - Right Achilles Tendon Rupture / Tear"
    assert _row(rows, "Embiid")["reason"] == "Injury/Illness - Illness"
    for r in rows:
        assert r["status"] in injuries.STATUSES
        assert r["team_abbr"] and r["team_abbr"] in r["matchup"]


def test_team_abbr_prefers_longest_nickname():
    assert team_abbr("CharlotteHornets") == "CHA"
    assert team_abbr("Brooklyn Nets") == "BKN"
    assert team_abbr("Philadelphia76ers") == "PHI"
    assert team_abbr("Portland Trail Blazers") == "POR"


def test_candidate_urls_newest_first_both_formats():
    urls = list(candidate_urls(datetime(2026, 1, 10, 17, 20, tzinfo=config.ET), lookback_hours=1))
    assert urls[0].endswith("2026-01-10_05_15PM.pdf")
    assert urls[1].endswith("2026-01-10_05_00PM.pdf")
    assert urls[2].endswith("2026-01-10_05PM.pdf")  # old hourly format
    assert urls[-1].endswith("2026-01-10_04_30PM.pdf")  # lookback stops at 4:20
    noon = list(candidate_urls(datetime(2026, 1, 10, 12, 5, tzinfo=config.ET), lookback_hours=1))
    assert noon[0].endswith("_12_00PM.pdf")


def test_never_uses_report_printed_after_cutoff(con, monkeypatch, pdf_2022):
    """The hourly '05PM' file is printed 5:30 PM; a 5:15 PM cutoff must skip it."""
    calls = []

    def fake_get_pdf(url, url_time_et=None):
        calls.append(url)
        return pdf_2022 if url.endswith("2022-01-10_05PM.pdf") else None

    monkeypatch.setattr(injuries, "get_pdf", fake_get_pdf)
    cutoff = datetime(2022, 1, 10, 17, 15, tzinfo=config.ET).astimezone(timezone.utc)
    assert injuries.ingest_for_cutoff(con, cutoff) is None  # only a too-late report exists
    assert any(u.endswith("_05PM.pdf") for u in calls)
    # with a later cutoff the same report is accepted
    late = datetime(2022, 1, 10, 17, 45, tzinfo=config.ET).astimezone(timezone.utc)
    url = injuries.ingest_for_cutoff(con, late)
    assert url and url.endswith("_05PM.pdf")
    n, = con.execute("SELECT count(*) FROM injury_status WHERE report_url = ?", [url]).fetchone()
    assert n == 105
