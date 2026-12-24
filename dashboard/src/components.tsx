import { useState, type ReactNode } from "react";
import { PUBLIC_DEMO, TEAM_COLORS, headshot } from "./lib";

export function Tile({ label, value, sub }: { label: string; value: ReactNode; sub?: ReactNode }) {
  return (
    <div className="card tile">
      <div className="label">{label}</div>
      <div className="value">{value}</div>
      {sub && <div className="sub">{sub}</div>}
    </div>
  );
}

/** A plain jersey in team colours with the player's initials (public demo stand-in for a photo). */
export function Jersey({ name, team, w, h }: { name: string; team?: string | null; w: number; h: number }) {
  const [body, trim] = TEAM_COLORS[team ?? ""] ?? ["#3a4257", "#9aa3b5"];
  const initials = name.split(" ").map((s) => s[0]).slice(0, 2).join("");
  const light = parseInt(body.slice(1, 3), 16) * 0.299 + parseInt(body.slice(3, 5), 16) * 0.587 + parseInt(body.slice(5, 7), 16) * 0.114 > 160;
  return (
    <div className="headshot jersey" style={{ width: w, height: h }} role="img" aria-label={`${name}${team ? `, ${team}` : ""}`}>
      <svg viewBox="0 0 100 100" width={Math.min(w, h) * 0.92} height={Math.min(w, h) * 0.92}>
        <path d="M30 8 Q50 22 70 8 L88 16 L80 40 L74 38 L74 94 L26 94 L26 38 L20 40 L12 16 Z"
              fill={body} stroke={trim} strokeWidth="3" strokeLinejoin="round" />
        <path d="M36 9 Q50 30 64 9" fill="none" stroke={trim} strokeWidth="4" />
        <text x="50" y="66" textAnchor="middle" fontSize="24" fontWeight="700" fill={light ? "#111" : "#fff"}
              fontFamily="system-ui, sans-serif">{initials}</text>
      </svg>
    </div>
  );
}

export function Headshot({ id, name, w, h, team }: { id: number; name: string; w: number; h: number; team?: string | null }) {
  const [failed, setFailed] = useState(false);
  if (PUBLIC_DEMO) return <Jersey name={name} team={team} w={w} h={h} />;
  const initials = name.split(" ").map((s) => s[0]).slice(0, 2).join("");
  return (
    <div className="headshot" style={{ width: w, height: h }}>
      {failed ? <div className="initials">{initials}</div> : (
        <img src={headshot(id)} alt="" width={w} height={h * 0.97} style={{ objectFit: "cover" }} onError={() => setFailed(true)} />
      )}
    </div>
  );
}

export function Skeleton({ h = 16, w = "100%" }: { h?: number; w?: number | string }) {
  return <div className="skeleton" style={{ height: h, width: w }} />;
}

export function Loading({ error }: { error?: string | null }) {
  if (error) {
    return (
      <div className="empty" role="alert">This page's data didn't load.{" "}
        {PUBLIC_DEMO ? "It may be updating, or your connection dropped." : <>Run <code>propscout export</code>, then try again. ({error})</>}
        <div className="clear"><button className="chip on" onClick={() => window.location.reload()}>Try again</button></div>
      </div>
    );
  }
  return (
    <div aria-busy>
      <Skeleton h={30} w="35%" /><Skeleton h={16} w="65%" />
      <div className="grid g4" style={{ marginTop: 24 }}>{[0, 1, 2, 3].map((i) => <Skeleton key={i} h={96} />)}</div>
      <Skeleton h={320} />
    </div>
  );
}

/** A player's name as a real link, so keyboards and screen readers can open the page too. */
export function PlayerLink({ id, stat, from, children }: { id?: number; stat: string; from: string; children: ReactNode }) {
  return <a className="plink" href={`#/player/${id}?stat=${stat}&from=${from}`} onClick={(e) => e.stopPropagation()}>{children}</a>;
}

export function Status({ s }: { s: string }) {
  return <span className={`status ${s}`}>{s}</span>;
}

export function Page({ title, lede, children }: { title: string; lede?: ReactNode; children: ReactNode }) {
  return (
    <div className="page">
      <h1>{title}</h1>
      {lede && <p className="lede">{lede}</p>}
      {children}
    </div>
  );
}
