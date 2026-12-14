-- Allow CPU-only submissions (gpu = null in radiant_solution.json) to record
-- gpu_requested = NULL in round_entries alongside gpu_observed = NULL.
ALTER TABLE round_entries
  ALTER COLUMN gpu_requested DROP NOT NULL;
