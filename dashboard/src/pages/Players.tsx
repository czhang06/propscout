import { useMemo, useState } from "react";
import { Headshot, Loading, Page } from "../components";
import { fmt, go, nameMatches, tagColor, useData } from "../lib";
import { RoleMap, type MapDot, type Region } from "../RoleMap";
import type { Axis, ClusterPlayer, Clusters } from "../types";

const VIEWS: [string, string][] = [["archetype", "Archetypes"], ["scoring", "Scoring"], ["playmaking", "Playmaking"], ["rebounding", "Rebounding"]];
const FAMILY = ["var(--c1)", "var(--c2)", "var(--c3)"];
const PCT = new Set(["usg", "fg3a_rate", "fta_rate", "ts", "start_rate"]);
const fmtFeat = (f: string, v: number | null | undefined) =>
  v == null || !Number.isFinite(v) ? "-" : PCT.has(f) ? fmt.pct(v, 0) : fmt.n(v, 1);

const colorOf = (ax: Axis, tag: number) => {
  if (ax.families) return FAMILY[ax.tags[tag]?.family ?? 0] ?? "var(--muted)";
  return tagColor(ax.ordinal, tag);
};

/** League distribution per stat (this season's players) for percentiles and z-scores. */
function useLeague(data: Clusters | null | undefined) {
  return useMemo(() => {
    const out: Record<string, { sorted: number[]; mean: number; sd: number }> = {};
    if (!data?.feature_labels) return out;
    for (const f of Object.keys(data.feature_labels)) {
      const v = Object.values(data.profiles).map((p) => p[f]).filter((x): x is number => x != null && Number.isFinite(x));
      const mean = v.reduce((a, b) => a + b, 0) / (v.length || 1);
      const sd = Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / (v.length || 1)) || 1;
      out[f] = { sorted: v.sort((a, b) => a - b), mean, sd };
    }
    return out;
  }, [data]);
}
const pctile = (sorted: number[], v: number) => {
  let lo = 0, hi = sorted.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (sorted[m] < v) lo = m + 1; else hi = m; }
  return sorted.length ? lo / sorted.length : 0.5;
};

export default function Players() {
  const { data, error } = useData<Clusters>("clusters");
  const [view, setView] = useState("archetype");
  const [layout, setLayout] = useState<"map" | "axes">("map");
  const [axes, setAxes] = useState<Record<string, [string, string]>>({});
  const [only, setOnly] = useState<number | null>(null);
  const [peek, setPeek] = useState<number | null>(null); // role hovered in the side list
  const focus = only ?? peek;
  const [q, setQ] = useState("");
  const [locate, setLocate] = useState<number | null>(null);
  const league = useLeague(data);
  const ax = data?.axes[view];

  const mode: "map" | "axes" = ax?.map && layout === "map" ? "map" : "axes";
  const [xf, yf] = axes[view] ?? (ax?.x && ax?.y ? [ax.x, ax.y] : ["fg3a_rate", "usg"]);

  const byId = useMemo(() => new Map(ax?.players.map((p) => [p.id, p]) ?? []), [ax]);
  const matches = q.length >= 2 && ax ? ax.players.filter((p) => nameMatches(p.name, q)).slice(0, 6) : [];

  const dots: MapDot[] = useMemo(() => {
    if (!ax || !data) return [];
    return ax.players.flatMap((p) => {
      const prof = data.profiles[p.id] ?? {};
      const x = mode === "map" ? p.x : prof[xf], y = mode === "map" ? p.y : prof[yf];
      if (x == null || y == null || !Number.isFinite(x) || !Number.isFinite(y)) return [];
      return [{ id: p.id, x, y, color: colorOf(ax, p.tag), group: p.tag, core: p.conf >= 0.55,
                dim: focus != null && p.tag !== focus, ring: !!p.flag || p.override, similar: p.similar }];
    });
  }, [ax, data, mode, xf, yf, focus]);

  const regions: Region[] = useMemo(() => (ax?.tags ?? []).map((t) => ({
    id: t.id, name: t.name, color: colorOf(ax!, t.id), active: focus === t.id,
  })), [ax, focus]);

  if (!data || !ax) return <Loading error={error} />;
  const labels = data.feature_labels;
  const pickView = (k: string) => { setView(k); setOnly(null); setPeek(null); };
  const setAxis = (i: 0 | 1, f: string) => setAxes({ ...axes, [view]: i === 0 ? [f, yf] : [xf, f] });

  return (
    <Page title="Player roles"
          lede={<>Every player with 150+ minutes this season ({data.season}). <strong>Archetypes</strong> group players on 15 stats at once:
            role size, shot diet, efficiency, creation, rebounding, defence and fouls. The other views each cover one part of the game.
            Hover or tap a dot to see the player and lines to their six most similar players; click it (or tap again) to open their page.</>}>
      <div className="toolbar roles">
        <div className="seg" role="tablist">
          {VIEWS.filter(([k]) => data.axes[k]).map(([k, label]) => (
            <button key={k} role="tab" aria-selected={view === k} className={view === k ? "on" : ""} onClick={() => pickView(k)}>
              {label}<span className="count">{data.axes[k].tags.length}</span>
            </button>
          ))}
        </div>
        <div className="finder">
          <input className="search" type="search" aria-label="Find a player" placeholder="Find a player" value={q} onChange={(e) => setQ(e.target.value)}
                 onKeyDown={(e) => e.key === "Enter" && matches[0] && go(`player/${matches[0].id}`)}
                 onBlur={() => setTimeout(() => setLocate(null), 150)} />
          {q.length >= 2 && matches.length === 0 && (
            <div className="suggest"><div className="muted small" style={{ padding: "8px 10px" }}>No player matches "{q}".</div></div>
          )}
          {matches.length > 0 && (
            <div className="suggest">
              {matches.map((p) => (
                <button key={p.id} onMouseEnter={() => setLocate(p.id)} onFocus={() => setLocate(p.id)}
                        onMouseLeave={() => setLocate(null)} onClick={() => go(`player/${p.id}?from=players`)}>
                  <span className="swatch" style={{ background: colorOf(ax, p.tag) }} />
                  <span className="nm">{p.name}</span><span className="muted small">{ax.tags[p.tag]?.name}</span>
                </button>
              ))}
            </div>
          )}
        </div>
      </div>

      <div className="rolegrid">
        <div className="card mapcard">
          <div className="maphead">
            {ax.map ? (
              <div className="seg small">
                <button aria-pressed={mode === "map"} className={mode === "map" ? "on" : ""} onClick={() => setLayout("map")}>Similarity map</button>
                <button aria-pressed={mode === "axes"} className={mode === "axes" ? "on" : ""} onClick={() => setLayout("axes")}>Pick two stats</button>
              </div>
            ) : <span className="muted small">Colour: role from all of this view's stats</span>}
            {mode === "axes" && (
              <div className="axpick">
                <label>X<select value={xf} onChange={(e) => setAxis(0, e.target.value)}>
                  {Object.entries(labels).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
                </select></label>
                <label>Y<select value={yf} onChange={(e) => setAxis(1, e.target.value)}>
                  {Object.entries(labels).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
                </select></label>
              </div>
            )}
          </div>
          <RoleMap dots={dots} regions={regions} mode={mode} viewKey={`${view}-${mode}-${xf}-${yf}`}
                   xLabel={labels[xf]} yLabel={labels[yf]}
                   fmtX={(v) => (PCT.has(xf) ? `${Math.round(v * 100)}%` : `${v}`)}
                   fmtY={(v) => (PCT.has(yf) ? `${Math.round(v * 100)}%` : `${v}`)}
                   highlight={locate} onPick={(id) => go(`player/${id}`)}
                   renderHover={(id) => <HoverCard p={byId.get(id)!} ax={ax} byId={byId} />} />
        </div>

        <aside className="card rolepanel">
          {only == null
            ? <RoleList ax={ax} onPick={(t) => { setOnly(t); setPeek(null); }} onPeek={setPeek} />
            : <RoleDetail ax={ax} tag={only} data={data} league={league} onBack={() => setOnly(null)} />}
        </aside>
      </div>
    </Page>
  );
}

function HoverCard({ p, ax, byId }: { p: ClusterPlayer; ax: Axis; byId: Map<number, ClusterPlayer> }) {
  const tag = ax.tags[p.tag];
  const fam = ax.families && tag?.family != null ? ax.families[tag.family]?.name : null;
  return (
    <>
      <div className="img"><Headshot id={p.id} name={p.name} team={p.team} w={176} h={126} /></div>
      <div className="body">
        <div className="name">{p.name}</div>
        <div className="muted small">{p.team} · {p.gp} games · {fmt.n(p.mpg)} min</div>
        <div className="rolechip"><span className="swatch" style={{ background: colorOf(ax, p.tag) }} />
          <span>{tag?.name}</span><span className="muted">{fmt.pct(p.conf, 0)}</span></div>
        {fam && <div className="muted small" style={{ marginTop: 2 }}>{fam}</div>}
        <div className="statline"><span><b>{fmt.n(p.pts)}</b> pts</span><span><b>{fmt.n(p.reb)}</b> reb</span><span><b>{fmt.n(p.ast)}</b> ast</span></div>
        {p.similar.length > 0 && (
          <div className="hint">Most similar: {p.similar.slice(0, 3).map((s) => byId.get(s)?.name).filter(Boolean).join(", ")}</div>
        )}
        {p.flag && <div className="hint">Claude flagged: may fit "{ax.tags[p.flag.suggested]?.name}"</div>}
      </div>
    </>
  );
}

function RoleList({ ax, onPick, onPeek }: { ax: Axis; onPick: (t: number) => void; onPeek: (t: number | null) => void }) {
  const total = ax.tags.reduce((a, t) => a + t.n, 0) || 1;
  const groups = ax.families
    ? ax.families.map((f) => ({ key: f.id, name: f.name, color: FAMILY[f.id], tags: ax.tags.filter((t) => t.family === f.id) }))
    : [{ key: -1, name: null as string | null, color: "", tags: ax.tags }];
  return (
    <div>
      <div className="panelhead"><h2>Roles</h2><span className="muted small">{total} players</span></div>
      {groups.map((g) => (
        <div key={g.key} className="family">
          {g.name && <div className="famname"><span className="swatch" style={{ background: g.color }} />{g.name}
            <span className="muted">{g.tags.reduce((a, t) => a + t.n, 0)}</span></div>}
          {g.tags.map((t) => (
            <button key={t.id} className="rolerow" onClick={() => onPick(t.id)}
                    onMouseEnter={() => onPeek(t.id)} onMouseLeave={() => onPeek(null)}
                    onFocus={() => onPeek(t.id)} onBlur={() => onPeek(null)}>
              <span className="rn">{!g.name && <span className="swatch" style={{ background: colorOf(ax, t.id) }} />}{t.name}</span>
              <span className="bar"><span style={{ width: `${Math.min(100, (t.n / total) * 250)}%`, background: colorOf(ax, t.id) }} /></span>
              <span className="muted small num">{t.n}</span>
            </button>
          ))}
        </div>
      ))}
      <div className="muted small" style={{ marginTop: 14 }}>Click a role to see what defines it and who's in it.
        A ring on a dot marks a player Claude flagged as possibly misplaced.</div>
    </div>
  );
}

function RoleDetail({ ax, tag, data, league, onBack }: {
  ax: Axis; tag: number; data: Clusters; onBack: () => void;
  league: Record<string, { sorted: number[]; mean: number; sd: number }>;
}) {
  const t = ax.tags[tag];
  const fam = ax.families && t.family != null ? ax.families[t.family]?.name : null;
  // What sets this role apart: its centre's biggest distances from the league average.
  const defining = Object.entries(t.centre)
    .filter(([f]) => league[f])
    .map(([f, v]) => ({ f, v, z: (v - league[f].mean) / league[f].sd, p: pctile(league[f].sorted, v) }))
    .sort((a, b) => Math.abs(b.z) - Math.abs(a.z)).slice(0, 5);
  const members = ax.players.filter((p) => p.tag === tag).sort((a, b) => b.mpg - a.mpg);
  return (
    <div className="detail" key={`${ax.x_label}-${tag}`}>
      <button className="back" onClick={onBack}>← All roles</button>
      <div className="dtitle"><span className="swatch" style={{ background: colorOf(ax, tag) }} />{t.name}</div>
      <div className="muted small">{fam ? `${fam} · ` : ""}{t.n} players this season</div>
      {t.description && <p className="explain">{t.description}</p>}
      {t.props && <><div className="sublabel">For props</div><p className="explain" style={{ marginTop: 4 }}>{t.props}</p></>}

      <div className="sublabel">What defines it</div>
      <div className="defs">
        {defining.map((d) => (
          <div key={d.f} className="def">
            <div className="dl"><span>{data.feature_labels[d.f] ?? d.f}</span><b>{fmtFeat(d.f, d.v)}</b></div>
            <div className="meter"><span className="fill" style={{ width: `${d.p * 100}%`, background: colorOf(ax, tag) }} /></div>
            <div className="muted tiny">{d.p >= 0.5 ? `higher than ${Math.round(d.p * 100)}% of players` : `lower than ${Math.round((1 - d.p) * 100)}% of players`}</div>
          </div>
        ))}
      </div>

      <div className="sublabel">Players <span className="muted">by minutes</span></div>
      <div className="members">
        {members.slice(0, 12).map((p) => (
          <button key={p.id} className="member" onClick={() => go(`player/${p.id}`)} title={p.name}>
            <span className="av"><Headshot id={p.id} name={p.name} team={p.team} w={34} h={34} /></span>
            <span className="mn">{p.name}</span>
            <span className="muted tiny">{fmt.n(p.pts)} / {fmt.n(p.reb)} / {fmt.n(p.ast)}</span>
          </button>
        ))}
      </div>
      {members.length > 12 && <div className="muted small" style={{ marginTop: 8 }}>+{members.length - 12} more on the map</div>}
    </div>
  );
}
