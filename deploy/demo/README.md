# PropScout public demo

A live, read-only copy of the [PropScout](https://github.com/czhang06/propscout) dashboard:
an NBA player-prop model that places **paper bets only** (simulated stakes on a virtual
bankroll) and scores them against real closing lines. Nothing here is a wager or advice.

- `data/` is pushed by the PropScout server every 30 minutes when something changes.
  Sportsbook prices are removed before publishing.
- The Performance page reads `data/performance.json`: weekly forecast scores, calibration of
  P(over), the paper-bet record and model changes. It is as fresh as the last push, not real-time.
- `.github/workflows/pages.yml` builds the dashboard from the code repo in public-demo
  mode (team-colour jerseys instead of player photos) and deploys it to GitHub Pages.
