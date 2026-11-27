import { useEffect } from "react";
import { fmt, prefetchAll, routeQuery, useData, useRoute } from "./lib";
import Bets from "./pages/Bets";
import Models from "./pages/Models";
import Overview from "./pages/Overview";
import Player from "./pages/Player";
import Players from "./pages/Players";
import Today from "./pages/Today";
import type { Meta } from "./types";

const TABS: [string, string][] = [["today", "Today"], ["overview", "Overview"], ["players", "Players"], ["bets", "Bets"], ["models", "Models"]];

export default function App() {
  const [page, arg] = useRoute();
  const meta = useData<Meta>("meta").data;
  useEffect(prefetchAll, []);
  // A player page opened from a prop belongs to Today (or Overview); opened from the role map, to Players.
  const from = routeQuery().get("from");
  const active = page === "player" ? (from === "today" || from === "overview" ? from : "players") : page;
  return (
    <div className="shell">
      <nav className="nav">
        <a href="#/today" className="brand"><span className="brand-dot" />PropScout</a>
        {TABS.map(([k, label]) => <a key={k} href={`#/${k}`} className={`tab ${active === k ? "active" : ""}`}>{label}</a>)}
        <span className="spacer" />
        {meta && <span className="stamp">updated {fmt.time(meta.generated_at)}</span>}
      </nav>
      <main>
        {page === "overview" ? <Overview /> : page === "players" ? <Players /> : page === "player" ? <Player key={arg} id={arg} />
          : page === "bets" ? <Bets /> : page === "models" ? <Models /> : <Today />}
      </main>
    </div>
  );
}
