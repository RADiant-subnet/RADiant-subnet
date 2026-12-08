-- Record the selector policy revision and effective share settings on each draw
-- so auditors can replay both historical ('greedy-v1') and balanced ('balanced-v2')
-- draws bit-for-bit across validator upgrades and rollbacks.
ALTER TABLE round_data_draws
  ADD COLUMN IF NOT EXISTS draw_policy TEXT NOT NULL DEFAULT 'greedy-v1',
  ADD COLUMN IF NOT EXISTS draw_policy_params JSONB NOT NULL DEFAULT '{}'::jsonb;
