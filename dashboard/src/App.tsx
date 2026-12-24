import { useEffect, useRef } from "react";
import { PUBLIC_DEMO, fmt, prefetchAll, routeQuery, useData, useRoute } from "./lib";
import Bets from "./pages/Bets";
import Models from "./pages/Models";
import Overview from "./pages/Overview";
import Performance from "./pages/Performance";
import Player from "./pages/Player";
import Players from "./pages/Players";
import Today from "./pages/Today";
import type { Meta } from "./types";

const TABS: [string, string][] = [["today", "Today"], ["overview", "Overview"], ["players", "Players"], ["bets", "Bets"], ["performance", "Performance"], ["models", "Models"]];

export default function App() {
  const [page, arg] = useRoute();
  const meta = useData<Meta>("meta").data;
  useEffect(prefetchAll, []);
  // A player page opened from a prop belongs to Today (or Overview, or Bets); opened from the role map, to Players.
  const from = routeQuery().get("from");
  const active = page === "player" ? (["today", "overview", "bets"].includes(from ?? "") ? from : "players") : page;
  // On phones the tab bar scrolls sideways: keep the current tab in view.
  const nav = useRef<HTMLElement>(null);
  useEffect(() => {
    const n = nav.current, tab = n?.querySelector<HTMLElement>(".tab.active");
    if (n && tab) n.scrollLeft = tab.offsetLeft - (n.clientWidth - tab.offsetWidth) / 2;
  }, [active]);
  return (
    <div className="shell">
      <nav className="nav" ref={nav}>
        <a href="#/today" className="brand"><span className="brand-dot" />PropScout</a>
        {TABS.map(([k, label]) => <a key={k} href={`#/${k}`} className={`tab ${active === k ? "active" : ""}`}>{label}</a>)}
        <span className="spacer" />
        {meta && <span className="stamp">updated {fmt.time(meta.generated_at)}</span>}
        {PUBLIC_DEMO && (
          <a className="gh-link" href="https://github.com/czhang06/propscout" target="_blank" rel="noopener noreferrer"
             aria-label="Source code on GitHub">
            <svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true" fill="currentColor">
              <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z" />
            </svg>
            <span>Code</span>
          </a>
        )}
      </nav>
      {PUBLIC_DEMO && (
        <div className="demo-note">
          Public demo of <a href="https://github.com/czhang06/propscout">PropScout</a>, refreshed from the live system. Paper bets only: nothing here is a wager or advice.
          Sportsbook prices are hidden and players are shown as team-colour jerseys.
        </div>
      )}
      <main>
        {page === "overview" ? <Overview /> : page === "players" ? <Players /> : page === "player" ? <Player key={arg} id={arg} />
          : page === "bets" ? <Bets /> : page === "performance" ? <Performance /> : page === "models" ? <Models /> : <Today />}
      </main>
    </div>
  );
}
