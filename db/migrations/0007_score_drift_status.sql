-- Add dedicated 'score_drift' status on round_entries for submissions whose
-- predictions drift across the three independently shuffled coordinator passes.

ALTER TABLE round_entries
  DROP CONSTRAINT IF EXISTS round_entries_status_check;

ALTER TABLE round_entries
  ADD CONSTRAINT round_entries_status_check
  CHECK (status IN ('pending', 'running', 'scored', 'failed', 'score_drift', 'infra_failed'));
