"""Weekly model monitoring: score settled games, check input drift, raise alerts.

  metrics.py   per-week scores and PSI (pure functions)
  rules.py     alert thresholds and the rules (pure functions)
  live.py      production predictions, rescored with the model version that made them
  backfill.py  the same metrics over past seasons, walk-forward
  store.py     tables, status file, log line
  weekly.py    the scheduled job
"""
