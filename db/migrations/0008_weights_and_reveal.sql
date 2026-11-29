-- 0008: emission weight_sets and solution reveal metadata (R7).
--
-- weight_sets records every weight vector computed by the owner validator
-- (served on GET /v1/weights for other validators / scripts/auditor.py).
-- Reveal metadata on submissions records when a stripped zip was published
-- to the public S3 prefix and its pinned HF repo was switched to public.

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

ALTER TABLE submissions
  ADD COLUMN revealed_at TIMESTAMPTZ,
  ADD COLUMN public_object_key TEXT,
  ADD COLUMN pin_public BOOLEAN NOT NULL DEFAULT false;

CREATE INDEX submissions_reveal_pending_idx
  ON submissions (campaign_id, id)
  WHERE state = 'scored' AND revealed_at IS NULL;
