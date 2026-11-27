import { useState } from "react";
import { CIRows, PitHistogram } from "../charts";
import { Loading, Page } from "../components";
import { STAT_NAME, fmt, useData } from "../lib";
import type { Models as M } from "../types";

const STATS = ["pts", "pra", "reb", "ast", "fg3m", "stl", "blk"];
const MODEL_LABEL: Record<string, string> = {
  lgbm_nb: "LightGBM", glm_poisson_nb2: "GLM", baseline_recent_avg_nb: "Baseline (NB)", baseline_recent_avg: "Baseline",
};
const MODEL_COLOR: Record<string, string> = { lgbm_nb: "var(--c1)", glm_poisson_nb2: "var(--c2)", baseline_recent_avg_nb: "var(--c3)" };

const MODEL_NAME: Record<string, string> = { lgbm: "LightGBM (gradient-boosted trees)", glm: "Regression (GLM)" };

export default function Models() {
  const { data, error } = useData<M>("models");
  const [stat, setStat] = useState("pts");
  const [abl, setAbl] = useState("lgbm");
  if (!data) return <Loading error={error} />;
  const res = data.main?.results ?? [];
  const wide = (model: string, st: string) => {
    const d = res.find((r) => r.model === model && r.stat === st && r.metric === "delta_nll");
    const p = res.find((r) => r.model === model && r.stat === st && r.metric === "delta_nll_by_player");
    return d ? { v: d.value, lo: Math.min(d.ci_lo ?? 0, p?.ci_lo ?? 0), hi: Math.max(d.ci_hi ?? 0, p?.ci_hi ?? 0) } : null;
  };
  const rows = ["lgbm_nb", "glm_poisson_nb2", "baseline_recent_avg_nb"].flatMap((m) => {
    const w = wide(m, stat);
    return w ? [{ key: m, label: MODEL_LABEL[m], ...w, color: MODEL_COLOR[m] }] : [];
  });
  const pit = data.reliability.filter((r) => r.model === "lgbm_nb" && r.stat === stat && r.kind === "pit")
    .sort((a, b) => a.bin_lo - b.bin_lo).map((r) => r.observed ?? 0);
  const cov = res.find((r) => r.model === "lgbm_nb" && r.stat === stat && r.metric === "coverage80");
  const ab = data.ablations.filter((a) => a.model === abl && a.stat === stat)
    .sort((a, b) => b.delta_nll - a.delta_nll)
    .map((a) => ({ key: a.removed, label: a.removed.replace(/_/g, " "), v: a.delta_nll, lo: a.ci_lo, hi: a.ci_hi,
                   color: a.verdict === "helps" ? "var(--c1)" : a.verdict === "hurts" ? "var(--c2)" : "var(--muted)" }));

  return (
    <Page title="Models"
          lede="Every model is scored the same way: refit month by month from October 2022 on earlier data only, then scored on
            players projected for 20+ minutes. Intervals are 95% bootstrap CIs (the wider of game-date and player clustering).">
      <div className="chips" style={{ marginBottom: 16 }}>
        {STATS.map((s) => <button key={s} className={`chip ${stat === s ? "on" : ""}`} onClick={() => setStat(s)}>{STAT_NAME[s]}</button>)}
      </div>
      <div className="grid g2">
        <div className="card">
          <h2>Versus the recent-average baseline</h2>
          <CIRows rows={rows} />
          <div className="muted small">Left of zero = better. A whole interval left of zero is a clear improvement.</div>
        </div>
        <div className="card">
          <h2>Calibration (LightGBM)</h2>
          <PitHistogram bins={pit} />
          <div className="muted small">80% intervals contain the result {fmt.pct(cov?.value, 1)} of the time (target 80%).</div>
        </div>
      </div>

      <div className="card section">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <h2 style={{ margin: 0 }}>What each feature group adds</h2>
          <div className="chips">
            {["lgbm", "glm"].map((m) => <button key={m} className={`chip ${abl === m ? "on" : ""}`} onClick={() => setAbl(m)}>{m === "lgbm" ? "LightGBM" : "GLM"}</button>)}
          </div>
        </div>
        <div style={{ marginTop: 12 }}>
          {ab.length ? <CIRows rows={ab} label="Δ log loss when the group is removed (right of zero = the group helps)" />
            : <div className="empty">No ablation for {STAT_NAME[stat]} with this model.</div>}
        </div>
      </div>

      <div className="grid g2 section">
        <div className="card">
          <h2>Champions</h2>
          <div className="tablewrap" tabIndex={0} role="region" aria-label="Table (scrolls sideways on small screens)"><table className="t"><tbody>
            {data.champions.map((c) => (
              <tr key={c.version} title={c.version}><td>{STAT_NAME[c.stat] ?? c.stat}</td>
                <td>{MODEL_NAME[c.model_type] ?? c.model_type}</td>
                <td className="num muted">data through {fmt.date(c.trained_through)}</td></tr>
            ))}
          </tbody></table></div>
        </div>
        <div className="card">
          <h2>Changelog</h2>
          {data.changelog.length ? data.changelog.slice(0, 8).map((c, i) => (
            <div key={i} className="small" style={{ padding: "6px 0", borderTop: i ? "1px solid var(--line)" : undefined }}>
              <span className="muted">{fmt.date(c.ts)} · {STAT_NAME[c.subject?.split("-")[0]] ?? c.kind}</span><div style={{ color: "var(--ink-2)" }}>{c.detail}</div>
            </div>
          )) : <div className="muted">No changes yet.</div>}
        </div>
      </div>
    </Page>
  );
}
