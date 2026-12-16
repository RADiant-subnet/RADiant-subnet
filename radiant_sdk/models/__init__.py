"""Versioned base classes.

A campaign manifest pins one:
  - ``radiant_sdk.models.v2:ChestXRayClassifierInference`` (current: single-image HTTP ``/inference`` API)
  - ``radiant_sdk.models.v1:ChestXRayClassifier`` (legacy: batched ``.npy`` volume evaluation for ``testnet-cxr-001``)
"""
