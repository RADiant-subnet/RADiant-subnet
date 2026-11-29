-- 0007: rounds, round_entries, and leader_history (R6).
--
-- One live ('running') round per campaign at a time.
-- Global MAX_ROUNDS_PER_24H is enforced across all campaigns in application code
-- under a transaction advisory lock.
-- Per-item predictions are stored keyed by opaque_item_id (never DataHive filenames)
-- and rounded to manifest.harness.prediction_decimals so R8 auditors reproduce
-- every round's scores bit-for-bit.

CREATE TABLE rounds (
  id BIGSERIAL PRIMARY KEY,
  campaign_id TEXT NOT NULL REFERENCES campaigns(id),
  round_ordinal INTEGER NOT NULL CHECK (round_ordinal >= 1),
  draw_id BIGINT REFERENCES round_data_draws(id),
  seed_block BIGINT NOT NULL CHECK (seed_block >= 0),
  seed_block_hash TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'running'
    CHECK (status IN ('running', 'completed', 'void')),
  void_reason TEXT,
  leader_submission_id BIGINT REFERENCES submissions(id),
  winner_submission_id BIGINT REFERENCES submissions(id),
  leader_quality DOUBLE PRECISION,
  overtaken BOOLEAN NOT NULL DEFAULT false,
  eligible_labels JSONB NOT NULL DEFAULT '[]'::jsonb,
  skipped_labels JSONB NOT NULL DEFAULT '[]'::jsonb,
  started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  heartbeat_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  settled_at TIMESTAMPTZ,
  UNIQUE (campaign_id, round_ordinal)
);

-- At most one live round per campaign.
CREATE UNIQUE INDEX rounds_one_live_per_campaign_uq
  ON rounds (campaign_id)
  WHERE status = 'running';

CREATE INDEX rounds_started_at_idx ON rounds (started_at DESC);

CREATE TABLE round_entries (
  id BIGSERIAL PRIMARY KEY,
  round_id BIGINT NOT NULL REFERENCES rounds(id) ON DELETE CASCADE,
  submission_id BIGINT NOT NULL REFERENCES submissions(id),
  role TEXT NOT NULL CHECK (role IN ('leader', 'challenger')),
  status TEXT NOT NULL DEFAULT 'pending'
    CHECK (status IN ('pending', 'running', 'scored', 'failed', 'infra_failed')),
  reason_code TEXT,
  gpu_requested TEXT NOT NULL,
  gpu_observed TEXT,
  host_load_s DOUBLE PRECISION,
  host_eval_s DOUBLE PRECISION,
  sandbox_wall_s DOUBLE PRECISION,
  cost_usd DOUBLE PRECISION,
  quality_score DOUBLE PRECISION,
  speed_score DOUBLE PRECISION,
  cost_score DOUBLE PRECISION,
  final_score DOUBLE PRECISION,
  per_label_metrics JSONB NOT NULL DEFAULT '{}'::jsonb,
  failed_items INTEGER NOT NULL DEFAULT 0,
  predictions_json JSONB,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  completed_at TIMESTAMPTZ,
  UNIQUE (round_id, submission_id)
);

CREATE INDEX round_entries_round_idx ON round_entries (round_id, role, id);

CREATE TABLE leader_history (
  id BIGSERIAL PRIMARY KEY,
  campaign_id TEXT NOT NULL REFERENCES campaigns(id),
  round_id BIGINT REFERENCES rounds(id),
  submission_id BIGINT REFERENCES submissions(id),
  hotkey TEXT,
  event TEXT NOT NULL CHECK (event IN ('seeded', 'overtaken', 'defended', 'vacated')),
  won_at_block BIGINT NOT NULL CHECK (won_at_block >= 0),
  is_seed_leader BOOLEAN NOT NULL DEFAULT false,
  score DOUBLE PRECISION,
  quality DOUBLE PRECISION,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX leader_history_campaign_idx ON leader_history (campaign_id, id DESC);
