-- Record the selector policy revision, share parameters, and effective replay inputs
-- on each draw. Policy-aware checkouts/audit tools can replay both historical
-- ('greedy-v1') and balanced ('balanced-v2') draws using the stored metadata.
-- Note on rollback: this additive migration keeps legacy worker inserts compatible
-- (defaulting draw_policy='greedy-v1', draw_policy_params='{}', draw_inputs_json=NULL),
-- but replaying 'balanced-v2' draws or running db.migrate after a code rollback requires
-- a checkout/audit tool and migrator that recognize 0002_draw_policy and balanced-v2.
ALTER TABLE round_data_draws
  ADD COLUMN IF NOT EXISTS draw_policy TEXT NOT NULL DEFAULT 'greedy-v1',
  ADD COLUMN IF NOT EXISTS draw_policy_params JSONB NOT NULL DEFAULT '{}'::jsonb,
  ADD COLUMN IF NOT EXISTS draw_inputs_json JSONB;
