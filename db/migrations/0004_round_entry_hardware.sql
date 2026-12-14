-- Record miner-requested CPU cores and RAM (MiB) on submissions and round_entries
-- alongside GPU so the public API, frontend, and independent auditor can inspect
-- and bit-for-bit recompute Modal Sandbox cost_usd (GPU + 3x Sandbox CPU + 3x Sandbox RAM).
-- Additive nullable columns keep historical testnet rows and legacy queries valid.
ALTER TABLE submissions
  ADD COLUMN IF NOT EXISTS cpus INTEGER CHECK (cpus IS NULL OR cpus > 0),
  ADD COLUMN IF NOT EXISTS memory_mib INTEGER CHECK (memory_mib IS NULL OR memory_mib >= 128);

ALTER TABLE round_entries
  ADD COLUMN IF NOT EXISTS cpus_requested INTEGER CHECK (cpus_requested IS NULL OR cpus_requested > 0),
  ADD COLUMN IF NOT EXISTS memory_mib_requested INTEGER CHECK (memory_mib_requested IS NULL OR memory_mib_requested >= 128),
  ADD COLUMN IF NOT EXISTS pricing_version TEXT;
