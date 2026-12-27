export type Meta = {
  generated_at: string; season: string; bankroll: number; open_exposure?: number;
  n_players: number; last_run: string | null; games_in_db: number; player_games: number;
  bets_needed?: number;
};

export type ClusterPlayer = {
  id: number; name: string; team: string; gp: number; mpg: number; x: number; y: number;
  tag: number; conf: number; probs: number[]; pts: number; reb: number; ast: number;
  flag: { suggested: number; reason: string } | null; override: boolean; similar: number[];
};
export type Tag = {
  id: number; name: string; description: string | null; props: string | null; n: number;
  family: number | null; centre: Record<string, number>;
};
export type Axis = {
  x: string | null; y: string | null; x_label: string; y_label: string; ordinal: boolean; map: boolean;
  features: string[]; families: { id: number; name: string }[] | null; tags: Tag[]; players: ClusterPlayer[];
};
export type Clusters = {
  season: string; axes: Record<string, Axis>;
  feature_labels: Record<string, string>; profiles: Record<string, Record<string, number | null>>;
};
export type Similar = { id: number; name: string; team: string; pts: number; reb: number; ast: number };

export type Game = {
  game_date: string; opp_abbr: string; is_home: boolean; min: number; pts: number; reb: number; ast: number;
  pra: number; fg3m: number; stl: number; blk: number;
  pts_ewm12?: number; reb_ewm12?: number; ast_ewm12?: number; pra_ewm12?: number; min_ewm4?: number;
  tag_scoring?: number; tag_playmaking?: number; tag_rebounding?: number;
};
export type Bet = {
  bet_id?: string; placed_at?: string; player_id?: number; player_name?: string; team_abbr?: string; opp_abbr?: string;
  tip_utc?: string; stat: string; side: string; line: number; odds_american: number; model_mean?: number;
  model_p: number; market_p: number; edge: number; ev?: number; stake?: number; status: string; actual?: number | null;
  pnl?: number | null; clv_p?: number | null; line_move?: number | null; explanation: string | null; dry_run: boolean;
  policy_version?: string;
};
export type Player = {
  id: number; name: string; team: string; gp: number; season: string;
  season_avg: Record<string, number>; last10_avg: Record<string, number>;
  roles: Record<string, {
    tag: number; name: string; conf: number; probs: number[]; flag: { suggested: number; reason: string } | null;
    family?: string | null; family_id?: number | null; similar?: Similar[];
  }>;
  games: Game[];
  comparables: { comp_id: number; name: string; rank: number; dist: number }[];
  predictions: { slate_date: string; stat: string; book: string; line: number; model_mean: number; p_over_model: number; p_over_fair: number; edge_over: number }[];
  bets: Bet[];
};

export type Lean = {
  player_id: number; player_name: string; team_abbr: string; opp_abbr: string; tip_utc: string; stat: string; book: string;
  line: number; over_american: number; under_american: number; model_mean: number; p_over_model: number;
  p_over_fair: number; edge_over: number;
};
export type Decision = {
  game_id: string; tip_utc: string; home: string | null; away: string | null; player_id: number; player_name: string;
  team: string | null; stat: string; line: number; book: string; side: string; odds: number; model_mean: number;
  model_p: number; market_p: number; edge: number; minutes: number | null; recent_avg: number | null;
  decision: "bet" | "pass"; reason: string; reasons?: string[]; stake: number | null; explanation: string | null; status: string | null;
};
export type Today = {
  decisions?: Decision[];
  run: { run_id: string; run_type: string; slate_date: string; started_at: string; n_games: number; n_lines: number; n_predictions: number; n_bets: number; notes: string } | null;
  leans: Lean[]; bets: Bet[];
  upcoming?: { tip_utc: string; games: number }[];
};

export type Summary = { bets: number; won: number | null; lost: number | null; staked: number | null; pnl: number | null; avg_clv_p: number | null; clv_n?: number | null; avg_line_move: number | null; beat_close_rate: number | null; roi: number | null };
export type PolicyScore = {
  policy_version: string; first_bet: string; last_bet: string; bets: number; open: number; won: number; lost: number;
  staked: number; pnl: number; roi: number | null; roi_lo: number | null; roi_hi: number | null;
  clv: number | null; clv_lo: number | null; clv_hi: number | null;
};
export type Bets = { summary: Summary; summary_dry: Summary; current_policy?: string; by_policy?: PolicyScore[]; ledger: { ts: string; event: string; amount: number; balance: number; settled?: number }[]; bets: Bet[] };

export type EvalRow = { model: string; stat: string; metric: string; value: number; ci_lo: number | null; ci_hi: number | null; n: number };
export type RelRow = { model: string; stat: string; kind: string; bin_lo: number; n: number; mean_pred: number | null; observed: number | null };
export type Ablation = { stat: string; removed: string; delta_nll: number; ci_lo: number; ci_hi: number; verdict: string; n: number; model: string };
export type Models = {
  main: { run_id: string; created_at: string; results: EvalRow[] } | null;
  reliability: RelRow[]; ablations: Ablation[];
  champions: { version: string; stat: string; model_type: string; trained_through: string; status: string }[];
  changelog: { ts: string; kind: string; subject: string; detail: string }[];
  hypotheses: { created_at: string; hypothesis: string; evidence: string; status: string }[];
  anchored?: Anchored | null;
};
export type VsMarket = { n: number; logloss: number; market: number; delta: number; ci_lo: number; ci_hi: number };
export type Anchored = {
  version: string; trained_at: string; n_settled: number; n_test: number; eligible: string[];
  overall: VsMarket; raw_model: VsMarket;
  segments: (VsMarket & { segment: string; eligible: boolean | null; bias: number | null; beta: number | null })[];
};

export type WeekRow = {
  stat: string; source: "live" | "backfill"; week_start: string; versions: string[]; partial: boolean;
  nll?: number; mae?: number; coverage80?: number; n_nll?: number; n_mae?: number; n_coverage80?: number;
};
export type CalBin = { bin_lo: number; n: number; mean_pred: number; observed: number; lo: number | null; hi: number | null; drawn: boolean };
export type Version = {
  ts: string; stat: string; version: string; model_type: string; trained_through: string; detail: string;
  kind: "promotion" | "refit" | "manual" | "initial";
};
type BetPeriod = { bets: number; won: number; lost: number; staked: number; pnl: number; units: number };
export type Performance = {
  last_game: string | null; target_coverage: number; live_origin: string; min_bin: number;
  weekly: WeekRow[]; versions: Version[];
  calibration: {
    stat: string; n: number; first: string; last: string; logloss_model: number; logloss_market: number;
    delta: number; delta_lo: number | null; delta_hi: number | null; bins: { model: CalBin[]; market: CalBin[] };
  }[];
  bets: {
    days: (BetPeriod & { game_date: string })[]; weeks: (BetPeriod & { week_start: string; clv: number | null; n_clv: number })[];
    open: number; clv: { mean: number | null; lo: number | null; hi: number | null; n: number; n_settled: number } | null;
  };
};
