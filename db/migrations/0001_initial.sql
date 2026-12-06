-- 0001_initial: complete pre-launch RADiant validator schema.
--
-- Consolidated pre-launch schema covering:
--   1. Campaigns (manifests, append-only fee history, reveal policy, emission caps)
--   2. Submissions, intake rejections, metagraph hotkeys, upload authorizations,
--      gating logs, disqualifications, and reveal metadata
--   3. Live DataHive round draws, label snapshots, seen-image backstop, and /usage audits
--   4. Rounds, round entries (rounded evidence predictions), and leader history
--   5. Emission weight_sets
--
-- Once a production database is live, never edit this file: add append-only
-- 0002_*.sql migrations instead.

-- ── 1. Campaigns ────────────────────────────────────────────────────────────

CREATE OR REPLACE FUNCTION radiant_valid_fee_history(history JSONB)
RETURNS BOOLEAN LANGUAGE plpgsql IMMUTABLE AS $$
DECLARE
  entry JSONB;
  amount NUMERIC;
  block NUMERIC;
  previous_block NUMERIC := -1;
BEGIN
  IF history IS NULL OR jsonb_typeof(history) <> 'array' OR jsonb_array_length(history) = 0 THEN
    RETURN FALSE;
  END IF;
  FOR entry IN SELECT value FROM jsonb_array_elements(history) LOOP
    IF jsonb_typeof(entry) <> 'object'
       OR NOT (entry ?& ARRAY['amount_tao', 'recipient', 'effective_from_block'])
       OR (entry - ARRAY['amount_tao', 'recipient', 'effective_from_block']) <> '{}'::jsonb
       OR jsonb_typeof(entry->'amount_tao') <> 'string'
       OR (entry->>'amount_tao') !~ '^[0-9]+(\.[0-9]+)?$'
       OR jsonb_typeof(entry->'recipient') <> 'string'
       OR (entry->>'recipient') !~ '^[^[:space:]]+$'
       OR jsonb_typeof(entry->'effective_from_block') <> 'number'
       OR (entry->>'effective_from_block') !~ '^[0-9]+$' THEN
      RETURN FALSE;
    END IF;
    amount := (entry->>'amount_tao')::NUMERIC;
    block := (entry->>'effective_from_block')::NUMERIC;
    IF amount * 1000000000 <> trunc(amount * 1000000000)
       OR amount * 1000000000 > 18446744073709551615
       OR block <= previous_block OR block > 9223372036854775807
       OR (previous_block = -1 AND block <> 0) THEN
      RETURN FALSE;
    END IF;
    previous_block := block;
  END LOOP;
  RETURN TRUE;
EXCEPTION WHEN invalid_text_representation OR numeric_value_out_of_range THEN
  RETURN FALSE;
END;
$$;

CREATE OR REPLACE FUNCTION radiant_valid_visibility(policy JSONB)
RETURNS BOOLEAN LANGUAGE plpgsql IMMUTABLE AS $$
BEGIN
  IF policy = '{"mode":"private"}'::jsonb THEN
    RETURN TRUE;
  END IF;
  RETURN COALESCE(
    policy->>'mode' = 'public_after_reveal'
    AND policy ?& ARRAY['mode', 'reveal_delay_s', 'fast_reveal_quality_threshold', 'fast_reveal_delay_s']
    AND (policy - ARRAY['mode', 'reveal_delay_s', 'fast_reveal_quality_threshold', 'fast_reveal_delay_s']) = '{}'::jsonb
    AND jsonb_typeof(policy->'reveal_delay_s') = 'number'
    AND (policy->>'reveal_delay_s') ~ '^[0-9]+$'
    AND (policy->>'reveal_delay_s')::NUMERIC BETWEEN 0 AND 2147483647
    AND (
      (jsonb_typeof(policy->'fast_reveal_quality_threshold') = 'null'
       AND jsonb_typeof(policy->'fast_reveal_delay_s') = 'null')
      OR (jsonb_typeof(policy->'fast_reveal_quality_threshold') = 'number'
          AND (policy->>'fast_reveal_quality_threshold')::NUMERIC > 0
          AND (policy->>'fast_reveal_quality_threshold')::NUMERIC <= 1
          AND jsonb_typeof(policy->'fast_reveal_delay_s') = 'number'
          AND (policy->>'fast_reveal_delay_s') ~ '^[0-9]+$'
          AND (policy->>'fast_reveal_delay_s')::NUMERIC BETWEEN 0 AND (policy->>'reveal_delay_s')::NUMERIC)
    ),
    FALSE);
EXCEPTION WHEN invalid_text_representation OR numeric_value_out_of_range THEN
  RETURN FALSE;
END;
$$;

CREATE TABLE campaigns (
  id TEXT PRIMARY KEY
    CHECK (id ~ '^[a-z0-9]([a-z0-9]|-(?!-)){0,22}[a-z0-9]$'),
  title TEXT NOT NULL CHECK (length(title) BETWEEN 1 AND 120),
  status TEXT NOT NULL DEFAULT 'draft'
    CHECK (status IN ('draft', 'open', 'closed', 'archived')),
  manifest_version INTEGER NOT NULL CHECK (manifest_version = 1),
  manifest JSONB NOT NULL CHECK (jsonb_typeof(manifest) = 'object' AND manifest->>'campaign_id' = id),
  manifest_hash TEXT NOT NULL UNIQUE CHECK (manifest_hash ~ '^sha256:[0-9a-f]{64}$'),
  submission_fee_history JSONB NOT NULL CHECK (radiant_valid_fee_history(submission_fee_history)),
  visibility JSONB NOT NULL CHECK (radiant_valid_visibility(visibility)),
  opened_at_block BIGINT CHECK (opened_at_block IS NULL OR opened_at_block >= 0),
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX campaigns_status_idx ON campaigns (status);

CREATE OR REPLACE FUNCTION radiant_campaign_guard() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  IF OLD.status <> 'draft'
     AND (NEW.manifest IS DISTINCT FROM OLD.manifest OR NEW.manifest_hash IS DISTINCT FROM OLD.manifest_hash) THEN
    RAISE EXCEPTION 'campaign % is %: its manifest is frozen', OLD.id, OLD.status;
  END IF;
  IF NEW.status IS DISTINCT FROM OLD.status AND NOT (
       (OLD.status = 'draft' AND NEW.status IN ('open', 'archived'))
    OR (OLD.status = 'open' AND NEW.status = 'closed')
    OR (OLD.status = 'closed' AND NEW.status IN ('open', 'archived'))) THEN
    RAISE EXCEPTION 'campaign % cannot move from % to %', OLD.id, OLD.status, NEW.status;
  END IF;
  IF jsonb_array_length(NEW.submission_fee_history) < jsonb_array_length(OLD.submission_fee_history)
     OR EXISTS (
       SELECT 1 FROM jsonb_array_elements(OLD.submission_fee_history) WITH ORDINALITY o(value, idx)
       WHERE NEW.submission_fee_history -> (idx::int - 1) IS DISTINCT FROM o.value) THEN
    RAISE EXCEPTION 'campaign % fee history is append-only', OLD.id;
  END IF;
  IF NEW.visibility IS DISTINCT FROM OLD.visibility THEN
    -- Serialise campaign visibility changes with reveal authorization in storage.visibility.
    PERFORM pg_advisory_xact_lock(hashtext('radiant_visibility:' || OLD.id));
  END IF;
  NEW.updated_at := now();
  RETURN NEW;
END;
$$;

CREATE TRIGGER campaigns_guard_trg
  BEFORE UPDATE ON campaigns
  FOR EACH ROW EXECUTE FUNCTION radiant_campaign_guard();

-- Open campaigns must never promise more than 100% of subnet emissions.
CREATE OR REPLACE FUNCTION radiant_emission_start_weight(manifest JSONB) RETURNS NUMERIC
LANGUAGE plpgsql IMMUTABLE AS $$
DECLARE
  raw JSONB := manifest -> 'emission_rule' -> 'start_weight';
  weight NUMERIC;
BEGIN
  IF raw IS NULL OR jsonb_typeof(raw) <> 'number' THEN
    RAISE EXCEPTION 'emission_rule.start_weight must be a number';
  END IF;
  weight := raw::TEXT::NUMERIC;
  IF weight < 0 OR weight > 1 THEN
    RAISE EXCEPTION 'emission_rule.start_weight must be in [0, 1], got %', weight;
  END IF;
  RETURN weight;
END;
$$;

CREATE OR REPLACE FUNCTION radiant_emission_sum_guard() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
  others NUMERIC;
  mine NUMERIC;
BEGIN
  IF NEW.status <> 'open' THEN
    RETURN NEW;
  END IF;
  -- Serialise concurrent openings so two cannot each see the other as closed.
  PERFORM pg_advisory_xact_lock(hashtext('radiant_emission_sum'));
  mine := radiant_emission_start_weight(NEW.manifest);
  SELECT COALESCE(SUM(radiant_emission_start_weight(manifest)), 0) INTO others
    FROM campaigns WHERE status = 'open' AND id <> NEW.id;
  IF mine + others > 1 THEN
    RAISE EXCEPTION 'opening % would take open start weights to %, over 1.0', NEW.id, mine + others;
  END IF;
  RETURN NEW;
END;
$$;

CREATE TRIGGER campaigns_emission_sum_trg
  BEFORE INSERT OR UPDATE ON campaigns
  FOR EACH ROW EXECUTE FUNCTION radiant_emission_sum_guard();

-- ── 2. Intake, uploads, gates, and reveal metadata ──────────────────────────

CREATE TABLE submissions (
  id BIGSERIAL PRIMARY KEY,
  campaign_id TEXT NOT NULL REFERENCES campaigns(id),
  hotkey TEXT NOT NULL,
  coldkey TEXT NOT NULL DEFAULT '',
  uid INTEGER,
  sha256 TEXT NOT NULL CHECK (sha256 ~ '^sha256:[0-9a-f]{64}$'),
  code_sha256 TEXT NOT NULL CHECK (code_sha256 ~ '^sha256:[0-9a-f]{64}$'),
  object_key TEXT NOT NULL,
  stripped_object_key TEXT,
  public_object_key TEXT,
  size_bytes BIGINT NOT NULL CHECK (size_bytes > 0),
  commit_block BIGINT NOT NULL CHECK (commit_block > 0),
  payment_block BIGINT,
  payment_tx INTEGER,
  fee_exempt BOOLEAN NOT NULL DEFAULT false,
  state TEXT NOT NULL DEFAULT 'pending' CHECK (state ~ '^[a-z0-9_]+$'),
  reason_code TEXT,
  reason_detail TEXT,
  infra_failures INTEGER NOT NULL DEFAULT 0,
  lease_until TIMESTAMPTZ,
  next_attempt_at TIMESTAMPTZ,
  gpu TEXT,
  weights_repo TEXT,
  weights_revision TEXT,
  weights_sha256 TEXT,
  image_id TEXT,
  qualification JSONB,
  pin_repo TEXT,
  pin_revision TEXT,
  pin_files JSONB,
  pin_public BOOLEAN NOT NULL DEFAULT false,
  revealed_at TIMESTAMPTZ,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  UNIQUE (campaign_id, sha256),
  CHECK ((payment_block IS NULL) = (payment_tx IS NULL))
);

CREATE UNIQUE INDEX submissions_payment_ref_uq ON submissions (payment_block, payment_tx)
  WHERE payment_block IS NOT NULL;
CREATE INDEX submissions_campaign_state_idx ON submissions (campaign_id, state);
CREATE INDEX submissions_state_idx ON submissions (state, id);
CREATE INDEX submissions_hotkey_idx ON submissions (hotkey);
CREATE INDEX submissions_reveal_pending_idx
  ON submissions (campaign_id, id)
  WHERE state = 'scored' AND revealed_at IS NULL;

CREATE TABLE submission_events (
  id BIGSERIAL PRIMARY KEY,
  submission_id BIGINT NOT NULL REFERENCES submissions(id),
  state TEXT NOT NULL,
  detail JSONB NOT NULL DEFAULT '{}'::jsonb,
  at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX submission_events_submission_idx ON submission_events (submission_id, at);

-- Only data-free logs are persisted for miners (build and qualification only).
CREATE TABLE submission_logs (
  submission_id BIGINT NOT NULL REFERENCES submissions(id),
  kind TEXT NOT NULL CHECK (kind IN ('build', 'qualification')),
  body TEXT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  PRIMARY KEY (submission_id, kind)
);

CREATE TABLE intake_rejections (
  hotkey TEXT NOT NULL,
  commit_block BIGINT NOT NULL,
  raw TEXT NOT NULL,
  campaign_id TEXT,
  sha256 TEXT,
  reason TEXT NOT NULL CHECK (reason ~ '^[a-z0-9_]+$'),
  first_seen TIMESTAMPTZ NOT NULL DEFAULT now(),
  last_seen TIMESTAMPTZ NOT NULL DEFAULT now(),
  reaped_at TIMESTAMPTZ,
  PRIMARY KEY (hotkey, commit_block, raw)
);
CREATE INDEX intake_rejections_sha_idx ON intake_rejections (sha256);

CREATE TABLE registered_hotkeys (
  hotkey TEXT PRIMARY KEY,
  uid INTEGER NOT NULL,
  coldkey TEXT NOT NULL DEFAULT '',
  synced_block BIGINT NOT NULL,
  synced_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE upload_authorizations (
  id BIGSERIAL PRIMARY KEY,
  hotkey TEXT NOT NULL,
  campaign_id TEXT NOT NULL REFERENCES campaigns(id),
  sha256 TEXT NOT NULL,
  object_key TEXT NOT NULL,
  size_bytes BIGINT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX upload_authorizations_hotkey_time_idx ON upload_authorizations (hotkey, created_at);

CREATE TABLE campaign_disqualifications (
  campaign_id TEXT NOT NULL REFERENCES campaigns(id),
  hotkey TEXT NOT NULL,
  reason TEXT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  PRIMARY KEY (campaign_id, hotkey)
);

-- ── 3. Live DataHive round draws, labels, and /usage audits ─────────────────

-- True labels, clinical findings, and DataHive filenames live ONLY in Postgres,
-- never on any Modal Volume or inside any miner sandbox.
CREATE TABLE round_data_draws (
  id BIGSERIAL PRIMARY KEY,
  campaign_id TEXT NOT NULL REFERENCES campaigns(id),
  round_ordinal INTEGER NOT NULL CHECK (round_ordinal >= 1),
  seed_block BIGINT NOT NULL CHECK (seed_block >= 0),
  seed_block_hash TEXT NOT NULL CHECK (length(seed_block_hash) >= 8),
  draw_seed TEXT NOT NULL CHECK (draw_seed ~ '^[0-9a-f]{64}$'),
  api_mode TEXT NOT NULL CHECK (api_mode IN ('spec', 'demo')),
  listing_json JSONB NOT NULL,
  listing_sha256 TEXT NOT NULL CHECK (listing_sha256 ~ '^sha256:[0-9a-f]{64}$'),
  volume_name TEXT,
  volume_state TEXT NOT NULL DEFAULT 'pending'
    CHECK (volume_state IN ('pending', 'uploaded', 'deleted', 'failed')),
  eligible_labels JSONB NOT NULL DEFAULT '[]'::jsonb,
  skipped_labels JSONB NOT NULL DEFAULT '[]'::jsonb,
  feedback_status TEXT CHECK (feedback_status IN ('used', 'unused')),
  feedback_invalid_json JSONB NOT NULL DEFAULT '[]'::jsonb,
  feedback_sent_at TIMESTAMPTZ,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  torn_down_at TIMESTAMPTZ,
  UNIQUE (campaign_id, round_ordinal)
);
CREATE INDEX round_data_draws_campaign_idx ON round_data_draws (campaign_id, created_at DESC);
CREATE INDEX round_data_draws_pending_feedback_idx
  ON round_data_draws (id)
  WHERE feedback_status IS NOT NULL AND feedback_sent_at IS NULL;

CREATE TABLE round_data_items (
  draw_id BIGINT NOT NULL REFERENCES round_data_draws(id) ON DELETE CASCADE,
  item_index INTEGER NOT NULL CHECK (item_index >= 0),
  filename TEXT NOT NULL,
  opaque_item_id TEXT NOT NULL CHECK (opaque_item_id ~ '^[0-9a-f]{64}$'),
  volume_token TEXT NOT NULL CHECK (volume_token ~ '^[0-9a-f]{32}$'),
  image_sha256 TEXT NOT NULL CHECK (image_sha256 ~ '^[0-9a-f]{64}$'),
  pixel_sha256 TEXT NOT NULL CHECK (pixel_sha256 ~ '^[0-9a-f]{64}$'),
  width INTEGER NOT NULL CHECK (width > 0),
  height INTEGER NOT NULL CHECK (height > 0),
  raw_bytes BIGINT NOT NULL CHECK (raw_bytes > 0),
  country TEXT,
  study_date TEXT,
  findings_json JSONB NOT NULL DEFAULT '[]'::jsonb,
  labels_json JSONB NOT NULL,
  feedback_status TEXT CHECK (feedback_status IN ('used', 'unused', 'invalid')),
  PRIMARY KEY (draw_id, item_index),
  UNIQUE (draw_id, volume_token),
  UNIQUE (draw_id, filename)
);

CREATE TABLE seen_eval_images (
  image_sha256 TEXT PRIMARY KEY CHECK (image_sha256 ~ '^[0-9a-f]{64}$'),
  filename TEXT NOT NULL,
  first_draw_id BIGINT REFERENCES round_data_draws(id),
  first_seen_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE datahive_fetch_log (
  id BIGSERIAL PRIMARY KEY,
  at TIMESTAMPTZ NOT NULL DEFAULT now(),
  event_type TEXT NOT NULL CHECK (event_type IN ('listed', 'url_issued', 'downloaded', 'metadata_read', 'feedback')),
  filename TEXT,
  draw_id BIGINT REFERENCES round_data_draws(id),
  detail JSONB NOT NULL DEFAULT '{}'::jsonb
);
CREATE INDEX datahive_fetch_log_at_idx ON datahive_fetch_log (at DESC);
CREATE INDEX datahive_fetch_log_file_idx ON datahive_fetch_log (filename, at DESC);

CREATE TABLE datahive_breach_alerts (
  id BIGSERIAL PRIMARY KEY,
  window_from TIMESTAMPTZ NOT NULL,
  window_to TIMESTAMPTZ NOT NULL,
  checked_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  findings_count INTEGER NOT NULL CHECK (findings_count >= 0),
  findings_json JSONB NOT NULL DEFAULT '[]'::jsonb,
  acknowledged BOOLEAN NOT NULL DEFAULT false
);

-- ── 4. Rounds, scored entries, and leader history ───────────────────────────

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

-- ── 5. Emission weight sets ─────────────────────────────────────────────────

CREATE TABLE weight_sets (
  id BIGSERIAL PRIMARY KEY,
  block_number BIGINT NOT NULL CHECK (block_number >= 0),
  burn_uid INTEGER NOT NULL CHECK (burn_uid >= 0),
  weights_json JSONB NOT NULL,
  breakdown_json JSONB NOT NULL,
  set_on_chain BOOLEAN NOT NULL DEFAULT false,
  tx_hash TEXT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX weight_sets_block_idx ON weight_sets (block_number DESC, id DESC);
