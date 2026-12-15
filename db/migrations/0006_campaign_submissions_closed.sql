-- Add the 'submissions_closed' campaign phase between 'open' and 'closed'.
--
-- Semantics:
--   - New uploads, payments, and on-chain commitments are barred (only 'open'
--     accepts new submissions).
--   - Already-ingested submissions finish gating and drain through final rounds.
--   - The crown holder continues receiving linearly decaying emissions (down to
--     floor_weight in the worst case) until the campaign moves to 'closed'.
--   - Both 'open' and 'submissions_closed' count toward the 1.0 active emission
--     start_weight cap.
--
-- Allowed lifecycle transitions:
--   draft -> open | archived
--   open -> submissions_closed | closed
--   submissions_closed -> open | closed
--   closed -> open | archived
--
-- Rollout order: deploy updated API, watcher, gate worker, round worker, and
-- weights loop (and coordinate independent auditors) BEFORE running this
-- migration and setting any campaign to 'submissions_closed'.
--
-- Operators can switch an open campaign directly in the SQL editor:
--   UPDATE campaigns SET status = 'submissions_closed' WHERE id = '<campaign-id>';

ALTER TABLE campaigns
  DROP CONSTRAINT IF EXISTS campaigns_status_check;

ALTER TABLE campaigns
  ADD CONSTRAINT campaigns_status_check
  CHECK (status IN ('draft', 'open', 'submissions_closed', 'closed', 'archived'));

CREATE OR REPLACE FUNCTION radiant_campaign_guard() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  IF OLD.status <> 'draft'
     AND (NEW.manifest IS DISTINCT FROM OLD.manifest OR NEW.manifest_hash IS DISTINCT FROM OLD.manifest_hash) THEN
    RAISE EXCEPTION 'campaign % is %: its manifest is frozen', OLD.id, OLD.status;
  END IF;
  IF NEW.status IS DISTINCT FROM OLD.status AND NOT (
       (OLD.status = 'draft' AND NEW.status IN ('open', 'archived'))
    OR (OLD.status = 'open' AND NEW.status IN ('submissions_closed', 'closed'))
    OR (OLD.status = 'submissions_closed' AND NEW.status IN ('open', 'closed'))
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

-- Active (open or submissions_closed) campaigns must never promise more than 100% of subnet emissions.
CREATE OR REPLACE FUNCTION radiant_emission_sum_guard() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
  others NUMERIC;
  mine NUMERIC;
BEGIN
  IF NEW.status NOT IN ('open', 'submissions_closed') THEN
    RETURN NEW;
  END IF;
  -- Serialise concurrent activations so two cannot each see the other as inactive.
  PERFORM pg_advisory_xact_lock(hashtext('radiant_emission_sum'));
  mine := radiant_emission_start_weight(NEW.manifest);
  SELECT COALESCE(SUM(radiant_emission_start_weight(manifest)), 0) INTO others
    FROM campaigns WHERE status IN ('open', 'submissions_closed') AND id <> NEW.id;
  IF mine + others > 1 THEN
    RAISE EXCEPTION 'activating % would take active start weights to %, over 1.0', NEW.id, mine + others;
  END IF;
  RETURN NEW;
END;
$$;
