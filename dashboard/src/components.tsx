import { useState, type ReactNode } from "react";
import { headshot } from "./lib";

export function Tile({ label, value, sub }: { label: string; value: ReactNode; sub?: ReactNode }) {
  return (
    <div className="card tile">
      <div className="label">{label}</div>
      <div className="value">{value}</div>
      {sub && <div className="sub">{sub}</div>}
    </div>
  );
}

export function Headshot({ id, name, w, h }: { id: number; name: string; w: number; h: number }) {
  const [failed, setFailed] = useState(false);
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
  if (error) return <div className="empty">Couldn't load data ({error}). Run `propscout export`.</div>;
  return (
    <div aria-busy>
      <Skeleton h={30} w="35%" /><Skeleton h={16} w="65%" />
      <div className="grid g4" style={{ marginTop: 24 }}>{[0, 1, 2, 3].map((i) => <Skeleton key={i} h={96} />)}</div>
      <Skeleton h={320} />
    </div>
  );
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
