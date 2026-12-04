import argparse
import sys
import types

import pytest

from scripts.r0 import base_models
from scripts.r0.base_models import CONDITION_TO_XRV, positives_from_findings
from scripts.r0.datahive import DataHiveError
from scripts.r0.report import GateStatus


def test_certainty_rule_and_previous_status():
    f = [
        {"condition": "Tuberculosis", "certainty": "definite"},
        {"condition": "Silicosis", "certainty": "probable"},
        {"condition": "Pneumonia", "certainty": "possible"},
        {"condition": "Pleural Effusion", "certainty": "definite", "status": "previous"},
        {"condition": "Normal", "certainty": "definite"},
    ]
    assert positives_from_findings(f) == {"tuberculosis", "silicosis"}


def test_condition_map_targets_real_xrv_heads():
    heads = {"Atelectasis", "Consolidation", "Infiltration", "Pneumothorax", "Edema", "Emphysema", "Fibrosis",
             "Effusion", "Pneumonia", "Pleural_Thickening", "Cardiomegaly", "Nodule", "Mass", "Hernia",
             "Lung Lesion", "Fracture", "Lung Opacity", "Enlarged Cardiomediastinum"}
    assert set(CONDITION_TO_XRV.values()) <= heads
    assert "tuberculosis" not in CONDITION_TO_XRV


def test_score_densenet_keeps_unrounded_scores_for_auroc(monkeypatch):
    import contextlib
    import numpy as np

    probs_arr = np.array([[0.5004], [0.5001]], dtype=np.float32)

    class FakeTensor:
        def __init__(self, arr):
            self._arr = arr

        def to(self, device):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

    class FakeModel:
        pathologies = ["Pneumonia"]

        def eval(self):
            return self

        def to(self, device):
            return self

        def __call__(self, batch):
            return FakeTensor(probs_arr)

    seen_scores = {}

    def fake_roc_auc_score(y_true, y_score):
        seen_scores["y_score"] = list(y_score)
        # Rank positive (index 0) above negative (index 1)
        if y_score[0] > y_score[1]:
            return 1.0
        if y_score[0] == y_score[1]:
            return 0.5
        return 0.0

    fake_torch = types.ModuleType("torch")
    fake_torch.from_numpy = lambda arr: FakeTensor(arr)
    fake_torch.no_grad = contextlib.nullcontext
    fake_xrv = types.ModuleType("torchxrayvision")
    fake_xrv.models = types.SimpleNamespace(DenseNet=lambda weights: FakeModel())
    fake_sklearn = types.ModuleType("sklearn")
    fake_metrics = types.ModuleType("sklearn.metrics")
    fake_metrics.roc_auc_score = fake_roc_auc_score

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torchxrayvision", fake_xrv)
    monkeypatch.setitem(sys.modules, "sklearn", fake_sklearn)
    monkeypatch.setitem(sys.modules, "sklearn.metrics", fake_metrics)
    monkeypatch.setattr(base_models, "preprocess", lambda b: np.zeros((1, 224, 224), dtype=np.float32))

    samples = [("pos.png", b"x", {"pneumonia"}), ("neg.png", b"y", set())]
    res = base_models.score_densenet(samples, "cpu")
    assert res.status is GateStatus.PASSED
    assert seen_scores["y_score"][0] > seen_scores["y_score"][1]
    assert res.details["per_label"]["pneumonia"]["auroc"] == 1.0


def test_licence_gates_fail_on_http_error_or_missing_licence(monkeypatch):
    import requests

    class FakeResp:
        def __init__(self, status_code, body):
            self.status_code = status_code
            self.ok = 200 <= status_code < 300
            self._body = body

        def json(self):
            return self._body

    def fake_get(url, timeout=20):
        if "pypi.org" in url:
            return FakeResp(200, {"info": {"version": "1.5.7", "license": "Apache-2.0", "classifiers": []}})
        if "rad-dino" in url:
            return FakeResp(503, {"error": "Service Unavailable"})
        return FakeResp(200, {"cardData": {}, "tags": [], "gated": False})

    monkeypatch.setattr(requests, "get", fake_get)
    res = {r.gate: r for r in base_models.licence_gates()}
    assert res["base_model_densenet_licence"].status is GateStatus.PASSED
    assert res["base_model_rad_dino_licence"].status is GateStatus.FAILED
    assert "503" in res["base_model_rad_dino_licence"].summary
    assert res["base_model_cxr_foundation_licence"].status is GateStatus.FAILED
    assert "could not be verified" in res["base_model_cxr_foundation_licence"].summary


def test_run_does_not_echo_raw_provider_error_into_summary(monkeypatch):
    fake_xrv = types.ModuleType("torchxrayvision")
    fake_sk = types.ModuleType("sklearn")
    monkeypatch.setitem(sys.modules, "torchxrayvision", fake_xrv)
    monkeypatch.setitem(sys.modules, "sklearn", fake_sk)
    monkeypatch.setenv("DATAHIVE_DEMO_API_BASE", "https://demo.datahive.example/api")
    monkeypatch.setenv("DATAHIVE_DEMO_API_KEY", "secret-demo-key-999")

    def boom():
        raise DataHiveError(401, "invalid key: secret-demo-key-999")

    monkeypatch.setattr(base_models, "load_demo", boom)
    args = argparse.Namespace(source="demo", images=None, labels=None, device="cpu", skip_licences=True)
    res = base_models.run(args)
    assert len(res) == 1
    assert res[0].status is GateStatus.FAILED
    assert "secret-demo-key-999" not in res[0].summary
    assert "401" in res[0].summary
    assert res[0].details["http_status"] == 401
