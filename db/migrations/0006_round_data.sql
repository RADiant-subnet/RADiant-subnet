-- 0006: live DataHive round draws, label snapshots, fetch log and breach alerts (R5).
--
-- True labels, clinical findings, and DataHive filenames live ONLY in these
-- Postgres tables — never on any Modal Volume or inside any miner sandbox.
-- Each drawn image gets a random 32-hex `volume_token` (`<token>.npy`) for the
-- ephemeral per-round Modal Volume and a keyed-HMAC `opaque_item_id` for R8
-- public audit evidence.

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
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  torn_down_at TIMESTAMPTZ,
  UNIQUE (campaign_id, round_ordinal)
);

CREATE INDEX round_data_draws_campaign_idx ON round_data_draws (campaign_id, created_at DESC);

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

-- Validator-side duplicate backstop: an image hash once evaluated is never drawn again.
CREATE TABLE seen_eval_images (
  image_sha256 TEXT PRIMARY KEY CHECK (image_sha256 ~ '^[0-9a-f]{64}$'),
  filename TEXT NOT NULL,
  first_draw_id BIGINT REFERENCES round_data_draws(id),
  first_seen_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Validator's own record of every DataHive API interaction, reconciled daily against GET /usage.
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

-- Daily /usage breach audit alerts.
CREATE TABLE datahive_breach_alerts (
  id BIGSERIAL PRIMARY KEY,
  window_from TIMESTAMPTZ NOT NULL,
  window_to TIMESTAMPTZ NOT NULL,
  checked_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  findings_count INTEGER NOT NULL CHECK (findings_count >= 0),
  findings_json JSONB NOT NULL DEFAULT '[]'::jsonb,
  acknowledged BOOLEAN NOT NULL DEFAULT false
);
