-- Narrow, settled-only evidence view for radiant_api (R7.5).
--
-- Exposes ONLY opaque_item_id and labels_json for completed rounds so the public
-- API can serve GET /v1/rounds/{id}/evidence without granting radiant_api access
-- to round_data_items (which stores DataHive filenames, image/pixel hashes,
-- volume tokens, and clinical findings) or to unsettled/void round labels.
CREATE OR REPLACE VIEW round_evidence_items AS
SELECT
  r.id AS round_id,
  i.item_index,
  i.opaque_item_id,
  i.labels_json
FROM rounds r
JOIN round_data_items i ON i.draw_id = r.draw_id
WHERE r.status = 'completed';
