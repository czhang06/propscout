import { useMemo, useState } from "react";
import { Scatter } from "../charts";
import { Headshot, Loading, Page } from "../components";
import { fmt, go, tagColor, useData } from "../lib";
import type { Clusters } from "../types";

const AXES: [string, string][] = [["scoring", "Scoring"], ["playmaking", "Playmaking"], ["rebounding", "Rebounding"]];

export default function Players() {
  const { data, error } = useData<Clusters>("clusters");
  const [axis, setAxis] = useState("scoring");
  const [only, setOnly] = useState<number | null>(null);
  const [q, setQ] = useState("");
  const ax = data?.axes[axis];

  const byId = useMemo(() => new Map(ax?.players.map((p) => [p.id, p]) ?? []), [ax]);
  const match = q.length >= 2 ? ax?.players.find((p) => p.name.toLowerCase().includes(q.toLowerCase())) : undefined;
  const dots = useMemo(() => (ax?.players ?? []).map((p) => ({
    id: p.id, x: p.x, y: p.y, color: tagColor(ax!.ordinal, p.tag),
    dim: only != null && p.tag !== only, ring: !!p.flag || p.override,
  })), [ax, only]);

  if (!data || !ax) return <Loading error={error} />;
  return (
    <Page title="Player roles"
          lede={<>Every player with 150+ minutes this season ({data.season}), placed by two of the stats that define the role.
            Colour is the role tag from the full model on all of the axis's stats. Hover (or tap) a dot for the player; click (or tap again) for their page.
            A ring marks players Claude flagged as possibly misplaced.</>}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 16, flexWrap: "wrap", marginBottom: 16 }}>
        <div className="chips">
          {AXES.map(([k, label]) => (
            <button key={k} className={`chip ${axis === k ? "on" : ""}`} onClick={() => { setAxis(k); setOnly(null); }}>{label}</button>
          ))}
        </div>
        <input className="search" placeholder="Find a player" value={q} onChange={(e) => setQ(e.target.value)}
               onKeyDown={(e) => e.key === "Enter" && match && go(`player/${match.id}`)} />
      </div>

      <div className="card" style={{ padding: "16px 12px 8px" }}>
        <Scatter dots={dots} xLabel={ax.x_label} yLabel={ax.y_label} highlight={match?.id ?? null}
                 onPick={(id) => go(`player/${id}`)}
                 renderHover={(id) => {
                   const p = byId.get(id)!;
                   const tag = ax.tags[p.tag];
                   return (
                     <>
                       <div className="img"><Headshot id={p.id} name={p.name} w={168} h={120} /></div>
                       <div className="body">
                         <div className="name">{p.name}</div>
                         <div className="muted small">{p.team} · {p.gp} games · {fmt.n(p.mpg)} min</div>
                         <div className="row" style={{ marginTop: 10 }}>
                           <span><span className="swatch" style={{ background: tagColor(ax.ordinal, p.tag) }} />{tag?.name}</span>
                           <span>{fmt.pct(p.conf, 0)}</span>
                         </div>
                         <div className="row"><span>{fmt.n(p.pts)} pts</span><span>{fmt.n(p.reb)} reb</span><span>{fmt.n(p.ast)} ast</span></div>
                         {p.flag && <div className="hint">Flagged: may fit "{ax.tags[p.flag.suggested]?.name}"</div>}
                         <div className="hint">Click for full analytics</div>
                       </div>
                     </>
                   );
                 }} />
      </div>

      <div className={`grid ${ax.tags.length === 4 ? "g4" : "g3"} section`} style={{ marginTop: 16 }}>
        {ax.tags.map((t) => (
          <button key={t.id} className="card" onClick={() => setOnly(only === t.id ? null : t.id)}
                  style={{ textAlign: "left", cursor: "pointer", borderColor: only === t.id ? "var(--ink-2)" : undefined }}>
            <div style={{ display: "flex", justifyContent: "space-between" }}>
              <strong><span className="swatch" style={{ background: tagColor(ax.ordinal, t.id) }} />{t.name}</strong>
              <span className="muted small">{t.n}</span>
            </div>
            <div className="explain">{t.props ?? t.description}</div>
          </button>
        ))}
      </div>
    </Page>
  );
}
