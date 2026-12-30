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

const MODEL_NAME: Record<string, string> = { lgbm: "LightGBM (gradient-boosted trees)", glm: "Regression (GLM)", calibrator: "Calibration of P(over)" };

export default function Models() {
  const { data, error } = useData<M>("models");
  const [stat, setStat] = useState("pts");
  const [ablPick, setAbl] = useState<string | null>(null);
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
  // Until one is picked, open on the model with the most groups tested for this stat.
  const nAbl = (m: string) => data.ablations.filter((a) => a.model === m && a.stat === stat).length;
  const abl = ablPick ?? (nAbl("glm") > nAbl("lgbm") ? "glm" : "lgbm");
  const helps = data.ablations.filter((a) => a.model === abl && a.stat === stat && a.verdict === "helps").length;
  const best = wide("lgbm_nb", stat);
  const ab = data.ablations.filter((a) => a.model === abl && a.stat === stat)
    .sort((a, b) => b.delta_nll - a.delta_nll)
    .map((a) => ({ key: a.removed, label: a.removed.replace(/_/g, " "), v: a.delta_nll, lo: a.ci_lo, hi: a.ci_hi,
                   color: a.verdict === "helps" ? "var(--c1)" : a.verdict === "hurts" ? "var(--c2)" : "var(--muted)" }));

  const anch = data.anchored;
  const STAT_SHORT: Record<string, string> = { pts: "pts", reb: "reb", ast: "ast", pra: "PRA" };
  const marketRows = anch ? [
    ...(anch.raw_model?.n ? [{ key: "raw", label: "Model as-is", v: anch.raw_model.delta, lo: anch.raw_model.ci_lo,
                              hi: anch.raw_model.ci_hi, color: "var(--c2)" }] : []),
    ...(anch.overall?.n ? [{ key: "all", label: "Anchored, all", v: anch.overall.delta, lo: anch.overall.ci_lo,
                            hi: anch.overall.ci_hi, color: "var(--c1)" }] : []),
    ...anch.segments.filter((g) => g.n).sort((a, b) => a.delta - b.delta).map((g) => {
      const [fam, st] = g.segment.split(":");
      return { key: g.segment, label: `${fam} · ${STAT_SHORT[st] ?? st}`, v: g.delta, lo: g.ci_lo, hi: g.ci_hi,
               color: g.eligible ? "var(--c1)" : "var(--muted)" };
    }),
  ] : [];

  return (
    <Page title="Models"
          lede="Every model is scored the same way: tested month by month from October 2022, trained on earlier data only, and scored on
            players projected for 20+ minutes. Intervals are 95% bootstrap CIs (the wider of game-date and player clustering).">
      <div className="chips" style={{ marginBottom: 16 }}>
        {STATS.map((s) => <button key={s} className={`chip ${stat === s ? "on" : ""}`} aria-pressed={stat === s} onClick={() => setStat(s)}>{STAT_NAME[s]}</button>)}
      </div>
      <div className="grid g2">
        <div className="card">
          <h2>Versus the recent-average baseline</h2>
          {best && <p className="takeaway"><b>{best.hi < 0 ? "LightGBM clearly predicts better than a recent average."
            : best.lo > 0 ? "A recent average predicts better than LightGBM here." : "LightGBM and a recent average are too close to call."}</b>{" "}
            Log loss measures how surprised a model was by what really happened, so lower is better.</p>}
          <CIRows rows={rows} />
          <div className="muted small">Left of zero = better. A whole interval left of zero is a clear improvement.</div>
        </div>
        <div className="card">
          <h2>Calibration (LightGBM)</h2>
          {cov && <p className="takeaway"><b>When the model gives an 80% range, the result lands inside it {fmt.pct(cov.value, 1)} of the time.</b></p>}
          <PitHistogram bins={pit} />
          <div className="muted small">Each bar counts results that landed in that tenth of the predicted range. Even bars at the dashed line mean the
            model's odds are honest; tall ends mean it is too sure of itself.</div>
        </div>
      </div>

      {anch && (
        <div className="card section">
          <h2>Versus the betting market (settled lines)</h2>
          {anch.raw_model?.n > 0 && <p className="takeaway"><b>{anch.raw_model.ci_lo > 0 ? "The market's odds are better than the model's on its own."
            : anch.raw_model.ci_hi < 0 ? "The model's odds are better than the market's." : "The model and the market are too close to call."}</b>{" "}
            So the agent starts from the market's odds and moves toward the model only as far as past results justify. That mix is called "anchored" below.</p>}
          <p className="muted small" style={{ marginTop: 0 }}>
            Predicting the stat is the easy part; a bet needs a better probability than the market's. On {anch.n_test.toLocaleString()} settled
            props scored week by week (each week fit only on earlier weeks), the model is anchored to the no-vig market and trusted only as far
            as it has earned, per archetype family and stat. A group can get bets only when its whole interval is left of zero.
            {" "}<b style={{ color: "var(--ink)" }}>{anch.eligible.length ? `Eligible now: ${anch.eligible.join(", ")}.` : "No group has earned bets yet, so policy v3 would place none."}</b>
          </p>
          <CIRows rows={marketRows} label="Δ log loss vs the market (left of zero = better than the market)" />
          <div className="muted small">Refit weekly · {fmt.date(anch.trained_at)} · {anch.n_settled.toLocaleString()} settled props.
            Policy v3 runs in shadow next to the current policy until a group qualifies.</div>
        </div>
      )}

      <div className="card section">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <h2 style={{ margin: 0 }}>What each feature group adds</h2>
          <div className="chips">
            {["lgbm", "glm"].map((m) => <button key={m} className={`chip ${abl === m ? "on" : ""}`} aria-pressed={abl === m} onClick={() => setAbl(m)}>{m === "lgbm" ? "LightGBM" : "GLM"}</button>)}
          </div>
        </div>
        <div style={{ marginTop: 12 }}>
          {ab.length > 0 && <p className="takeaway" style={{ marginTop: 0 }}><b>{helps} of the {ab.length} input {ab.length === 1 ? "group" : "groups"} tested clearly {helps === 1 ? "helps" : "help"} {STAT_NAME[stat].toLowerCase()}.</b>{" "}
            Each row takes one group of inputs away; if the predictions get worse, that group was helping.</p>}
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
