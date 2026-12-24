"""Versioned base classes. Campaigns pin radiant_sdk.models.v1:ChestXRayClassifier."""

# Pure-stdlib contract constants shared by static checks (g3) and v1 base class
# so radiant_sdk.checks can be imported under `/usr/local/bin/python -S -P` without numpy.
REQUIRED_METHODS = (
    "load_model",
    "load_model_checkpoint",
    "predict",
    "map_to_labels",
)

RESERVED_METHODS = frozenset({
    "handle_inference_request",
    "create_http_server",
    "serve",
    "__init_subclass__",
})

