"""Unit tests for experimental CXR vector-embedding EDA pipeline."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, PngImagePlugin

from data import standin
from data.datahive_client import DataHiveClient
from experimental.embedding_eda import (
    analysis,
    cli,
    datahive_fetch,
    env_utils,
    metadata,
    modal_worker,
    models,
    plots,
)


def _make_16bit_png(arr: np.ndarray) -> bytes:
    img = Image.fromarray(arr.astype(np.uint16))
    info = PngImagePlugin.PngInfo()
    info.add_text("PatientName", "SECRET_NAME_DO_NOT_LEAK")
    buf = io.BytesIO()
    img.save(buf, format="PNG", pnginfo=info)
    return buf.getvalue()


def test_dotenv_recycling_and_staging_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join([
            "# Owner validator .env",
            "DATAHIVE_API_BASE='https://api-stg.datahive.example/api'",
            'DATAHIVE_API_KEY="secret-dh-key"',
            "DATAHIVE_API_MODE=spec  # inline comment",
            "export MODAL_TOKEN_ID=ak-test-123",
            "MODAL_TOKEN_SECRET=as-test-456",
            "HF_PIN_TOKEN=hf_pin_fallback",
            "DATAHIVE_FETCH_CONCURRENCY=12",
            "DATAHIVE_MAX_RPM=55",
        ]),
        encoding="utf-8",
    )
    for key in (
        "DATAHIVE_API_BASE",
        "DATAHIVE_API_KEY",
        "DATAHIVE_API_MODE",
        "MODAL_TOKEN_ID",
        "MODAL_TOKEN_SECRET",
        "HF_TOKEN",
        "HF_PIN_TOKEN",
        "DATAHIVE_FETCH_CONCURRENCY",
        "DATAHIVE_MAX_RPM",
    ):
        monkeypatch.delenv(key, raising=False)

    env_utils.load_env_file(env_file)
    cfg = env_utils.EdaRuntimeConfig.from_env()
    assert cfg.datahive_api_base == "https://api-stg.datahive.example/api"
    assert cfg.datahive_api_key == "secret-dh-key"
    assert cfg.datahive_api_mode == "spec"
    assert cfg.modal_token_id == "ak-test-123"
    assert cfg.modal_token_secret == "as-test-456"
    assert cfg.hf_token == "hf_pin_fallback"
    assert cfg.datahive_concurrency == 12
    assert cfg.datahive_max_rpm == 55

    # Staging guard passes staging/localhost and refuses production hostnames.
    env_utils.assert_staging_url("https://api-stg.datahive.example/api")
    env_utils.assert_staging_url("http://127.0.0.1:8080/api")
    with pytest.raises(RuntimeError, match="non-staging"):
        env_utils.assert_staging_url("https://api.datahive.example/api")
    env_utils.assert_staging_url("https://api.datahive.example/api", allow_non_staging=True)


def test_parse_study_metadata_exact_datahive_schema():
    # Exact example payload from DataHive staging API.
    entry = {
        "filename": "2.25.100462970807107701064431486801059691785.png",
        "date": "2026-12-10",
        "acquisition_date": "2026-09-02",
        "country": "ZA",
        "sex": "M",
        "size_bytes": 368939,
        "sha256": "fdd9d981c3229931006c137554fe25bb71a757c5594d3d7d70328e8ab698e1a9",
        "findings": [
            {
                "condition": "silicosis",
                "descriptors": ["reticular"],
                "laterality": "left",
                "location": "upper zone",
                "certainty": "definite",
            },
            {
                "condition": "tuberculosis",
                "descriptors": ["consolidation"],
                "laterality": "bilateral",
                "location": "mid zone",
                "certainty": "definite",
            },
        ],
    }
    rec = metadata.parse_study_metadata(entry, token="a" * 32, width=2048, height=2500)
    assert rec.country == "ZA"
    assert rec.sex == "M"
    assert rec.acquisition_month == "2026-09"
    assert rec.labels == {"tuberculosis": 1, "silicosis": 1, "pneumonia": 0, "fibrosis": 0}
    assert rec.primary_condition == "co-occurring"
    assert rec.condition_combo == "silicosis + tuberculosis"
    assert rec.finding_burden == "co-occurring (2+)"
    assert rec.laterality == "bilateral"
    assert rec.location == "mixed"
    assert rec.certainty == "definite"
    assert rec.primary_descriptor == "multi_descriptor"
    assert rec.descriptors == ("consolidation", "reticular")
    assert rec.is_diseased and not rec.is_normal

    # Possible-only study is kept distinct from normal so certainty clustering includes it.
    possible_entry = {
        "filename": "p.png",
        "country": "ZA",
        "sex": "F",
        "findings": [{"condition": "pneumonia", "descriptors": ["opacity"], "laterality": "right", "location": "lower zone", "certainty": "possible"}],
    }
    rec_p = metadata.parse_study_metadata(possible_entry, token="b" * 32)
    assert rec_p.labels == {"tuberculosis": 0, "silicosis": 0, "pneumonia": 0, "fibrosis": 0}
    assert rec_p.primary_condition == "possible_only"
    assert rec_p.certainty == "possible"
    assert rec_p.laterality == "right"
    assert rec_p.location == "lower zone"
    assert rec_p.primary_descriptor == "opacity"
    assert rec_p.is_diseased

    # Normal study
    normal_entry = {"filename": "n.png", "country": "ZA", "sex": "F", "findings": [{"condition": "normal", "certainty": "definite"}]}
    rec_n = metadata.parse_study_metadata(normal_entry, token="c" * 32)
    assert rec_n.is_normal and not rec_n.is_diseased
    assert rec_n.primary_condition == "normal"
    assert rec_n.laterality == "normal"


def test_select_cohort_entries_filters_country_and_stratifies_deterministically():
    listing: list[dict[str, Any]] = []
    idx = 0
    # Non-ZA countries that must be excluded when country="ZA"
    for c in ("BW", "NA", "ZW"):
        for _ in range(10):
            listing.append({"filename": f"s_{idx:04d}.png", "sha256": f"{idx:064x}", "country": c, "findings": [{"condition": "tuberculosis", "certainty": "definite"}]})
            idx += 1
    # ZA: 5 co-occurring, 10 single-condition, 50 normal
    for _ in range(5):
        listing.append({"filename": f"s_{idx:04d}.png", "sha256": f"{idx:064x}", "country": "ZA",
                        "findings": [{"condition": "silicosis", "certainty": "definite"}, {"condition": "tuberculosis", "certainty": "definite"}]})
        idx += 1
    for _ in range(10):
        listing.append({"filename": f"s_{idx:04d}.png", "sha256": f"{idx:064x}", "country": "ZA",
                        "findings": [{"condition": "pneumonia", "certainty": "definite"}]})
        idx += 1
    for _ in range(50):
        listing.append({"filename": f"s_{idx:04d}.png", "sha256": f"{idx:064x}", "country": "ZA",
                        "findings": [{"condition": "normal", "certainty": "definite"}]})
        idx += 1

    chosen, total_za = datahive_fetch.select_cohort_entries(listing, country="ZA", limit=25, seed=42, sampling="stratified")
    chosen_rev, _ = datahive_fetch.select_cohort_entries(list(reversed(listing)), country="ZA", limit=25, seed=42, sampling="stratified")
    assert total_za == 65
    assert len(chosen) == 25
    assert chosen == chosen_rev
    assert all(e["country"] == "ZA" for e in chosen)
    # Stratified keeps all 5 co-occurring + all 10 single-condition + 10 normals.
    parsed = [metadata.parse_study_metadata(e, token=f"{i:032x}") for i, e in enumerate(chosen)]
    assert sum(1 for r in parsed if r.primary_condition == "co-occurring") == 5
    assert sum(1 for r in parsed if r.primary_condition == "pneumonia") == 10
    assert sum(1 for r in parsed if r.is_normal) == 10


def test_fetch_and_stage_cohort_end_to_end_with_standin(tmp_path: Path):
    recs: list[standin.StandInRecord] = []
    for i in range(8):
        arr = np.full((32, 32), 200 + i * 300, dtype=np.uint16)
        arr[0, 0] = i
        country = "ZA" if i < 6 else "BW"
        findings = (
            [{"condition": "tuberculosis", "descriptors": ["cavitation"], "laterality": "left", "location": "upper zone", "certainty": "definite"}]
            if i % 2 == 0
            else [{"condition": "normal", "certainty": "definite"}]
        )
        recs.append(
            standin.StandInRecord(
                filename=f"2.25.100.{i:03d}.png",
                png_bytes=_make_16bit_png(arr),
                findings=findings,
                date="2026-12-10",
                country=country,
                sex="M" if i % 2 == 0 else "F",
            )
        )
    store = standin.StandInStore(recs, api_key="test-key")
    with standin.running_standin(store) as base_url:
        client = DataHiveClient(base_url, "test-key", mode="spec")
        cohort = datahive_fetch.fetch_and_stage_cohort(
            client,
            cache_dir=tmp_path / "cache",
            country="ZA",
            limit=5,
            seed=42,
            concurrency=2,
        )
        assert len(cohort.records) == 5
        assert all(r.country == "ZA" for r in cohort.records)
        assert len(cohort.served_filenames) == 5
        # Verify stripped bare uint16 .npy contains zero PNG metadata.
        for rec in cohort.records:
            p = cohort.npy_dir / f"{rec.token}.npy"
            raw = p.read_bytes()
            assert b"SECRET_NAME" not in raw
            loaded = np.load(io.BytesIO(raw), allow_pickle=False)
            assert loaded.dtype == np.uint16 and loaded.shape == (32, 32)

        # Posting staging feedback marks them unused cleanly.
        accepted = datahive_fetch.post_staging_feedback(client, cohort.served_filenames, status="unused")
        assert accepted == 5

        # Resume reuses cached .npy files without re-downloading when pool is reset.
        client.reset()
        cohort2 = datahive_fetch.fetch_and_stage_cohort(
            client,
            cache_dir=tmp_path / "cache",
            country="ZA",
            limit=5,
            seed=42,
            resume=True,
        )
        assert cohort2.served_filenames == ()
        assert [r.token for r in cohort2.records] == [r.token for r in cohort.records]


def test_uint16_windowing_and_modal_preflight_skips(tmp_path: Path):
    # 12-bit image spanning [0, 4095] must window cleanly to full [0, 255] RGB contrast.
    arr12 = np.linspace(0, 4095, 64 * 64, dtype=np.uint16).reshape(64, 64)
    pil = models.uint16_to_rgb_pil(arr12)
    assert pil.mode == "RGB" and pil.size == (64, 64)
    u8 = np.asarray(pil)
    assert int(u8.min()) == 0 and int(u8.max()) == 255

    # Pre-flight skip: gated medsiglip/medgemma2 without HF token + chexzero/mavl without checkpoints skip locally with zero Modal calls.
    res = modal_worker.run_modal_embedding_extraction(
        npy_dir=tmp_path,
        tokens=[],
        models=["medsiglip", "medgemma2", "chexzero", "mavl"],
        embeddings_dir=tmp_path / "emb",
        hf_token="",
        checkpoints={},
    )
    assert res["medsiglip"]["status"] == "skipped"
    assert res["medgemma2"]["status"] == "skipped"
    assert res["chexzero"]["status"] == "skipped"
    assert res["mavl"]["status"] == "skipped"

    # Local filesystem checkpoint path is rejected clearly for remote Modal worker.
    with pytest.raises(ValueError, match="gdrive://<id>"):
        modal_worker.run_modal_embedding_extraction(
            npy_dir=tmp_path,
            tokens=[],
            models=["chexzero"],
            embeddings_dir=tmp_path / "emb",
            checkpoints={"chexzero": "/local/only/best.pt"},
        )

    # Checkpoint URI validation
    with pytest.raises(ValueError, match="https://"):
        models._resolve_checkpoint_file("http://insecure.example/ckpt.pt")
    with pytest.raises(ValueError, match="gdrive://"):
        models._resolve_checkpoint_file("gdrive://")
    with pytest.raises(ValueError, match="hf://"):
        models._resolve_checkpoint_file("hf://only-org/no-filename")


def test_modal_global_function_registration_and_remote_container_import_isolation():
    """Verify @app.function is registered at global scope, accepts .with_options(), and imports without `data`."""
    import modal

    assert modal_worker.app is not None
    assert modal_worker.extract_single_model_remote is not None
    vol = modal.Volume.from_name("radiant-eda-test-dummy", create_if_missing=False, version=2)
    configured = modal_worker.extract_single_model_remote.with_options(
        gpu="L40S",
        timeout=600,
        volumes={"/inputs": vol.read_only()},
        secrets=[modal.Secret.from_dict({"HF_TOKEN": "hf_dummy"})],
    )
    assert configured is not None

    # Simulate Modal's remote GPU container where ONLY `experimental` is mounted (no `data` package).
    import subprocess
    import sys

    probe = (
        "import sys\n"
        "class _BlockData:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'data' or fullname.startswith('data.'):\n"
        "            raise ModuleNotFoundError(f'blocked in modal container: {fullname}')\n"
        "sys.meta_path.insert(0, _BlockData())\n"
        "import experimental.embedding_eda.modal_worker as mw\n"
        "assert mw.extract_single_model_remote is not None\n"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Remote container import failed:\n{proc.stderr}"


def test_fetch_stops_early_on_daily_download_limit(tmp_path: Path):
    """When DataHive returns HTTP 429 'Daily download limit reached.', abort remaining downloads and keep staged studies."""
    from data.datahive_client import DataHiveError

    arr = np.full((16, 16), 500, dtype=np.uint16)
    png_bytes = _make_16bit_png(arr)
    listing = [
        {"filename": f"s_{i:03d}.png", "country": "ZA", "findings": [{"condition": "normal", "certainty": "definite"}]}
        for i in range(10)
    ]

    class _QuotaClient:
        mode = "spec"

        def __init__(self, state: dict[str, int]):
            self._state = state
            self.last_url_served = False

        def clone(self):
            return _QuotaClient(self._state)

        def list_all_files(self, **_kwargs):
            return listing

        def download_image(self, filename: str, expected_sha256=None):
            self._state["calls"] += 1
            if self._state["calls"] <= 2:
                import hashlib
                from data.datahive_client import DownloadedImage

                self.last_url_served = True
                return DownloadedImage(
                    filename=filename,
                    data=png_bytes,
                    sha256=hashlib.sha256(png_bytes).hexdigest(),
                    expected_sha256=None,
                    link_s=0.01,
                    download_s=0.01,
                )
            self.last_url_served = False
            raise DataHiveError(429, '{"error":"Daily download limit reached."}', request_id="test")

    state = {"calls": 0}
    cohort = datahive_fetch.fetch_and_stage_cohort(
        _QuotaClient(state),  # type: ignore[arg-type]
        cache_dir=tmp_path / "cache",
        country="ZA",
        limit=10,
        concurrency=1,
    )
    assert len(cohort.records) == 2
    assert len(cohort.served_filenames) == 2
    # Must stop immediately on the 1st daily-limit 429 (call #3) instead of hammering calls #4..#10!
    assert state["calls"] == 3


def test_biovil_t_mavl_and_chexzero_synthetic_checkpoint_loaders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Exercise exact upstream state_dict key schemas + forward shapes when torch/torchvision are installed."""
    torch = pytest.importorskip("torch")
    nn = torch.nn
    tv_models = pytest.importorskip("torchvision.models")

    dummy_imgs = [
        np.linspace(100, 4000, 64 * 64, dtype=np.uint16).reshape(64, 64),
        np.linspace(500, 60000, 64 * 64, dtype=np.uint16).reshape(64, 64),
    ]

    # 1) BioViL-T MultiImageEncoder + 512->128->128 MLP projector schema (microsoft/hi-ml)
    rn50 = tv_models.resnet50(weights=None)
    biovil_sd: dict[str, Any] = {f"encoder.encoder.{k}": v for k, v in rn50.state_dict().items() if not k.startswith("fc.")}
    biovil_sd["encoder.backbone_to_vit.weight"] = torch.randn(256, 2048, 1, 1) * 0.02
    biovil_sd["encoder.missing_previous_emb"] = torch.randn(1, 256, 1, 1) * 0.02
    proj = nn.Sequential(
        nn.Conv2d(512, 128, kernel_size=1, bias=False),
        nn.BatchNorm2d(128),
        nn.ReLU(inplace=True),
        nn.Conv2d(128, 128, kernel_size=1, bias=True),
    )
    for k, v in proj.state_dict().items():
        biovil_sd[f"projector.model.{k}"] = v
    biovil_ckpt = tmp_path / "biovil_t_image_model_proj_size_128.pt"
    torch.save(biovil_sd, biovil_ckpt)

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda **kwargs: str(biovil_ckpt))
    biovil_encode = models.build_extractor("biovil_t", device="cpu")
    biovil_out = biovil_encode(dummy_imgs)
    assert biovil_out.shape == (2, 128)
    assert np.isfinite(biovil_out).all()

    # 2) MAVL ResNet-50 layer3 (`backbone.*`) + AttentionPool2d (`pool.*`) schema (hieuvmphan/CVPR2024_MAVL)
    mavl_backbone = nn.Sequential(*list(tv_models.resnet50(weights=None).children())[:-3])
    mavl_sd: dict[str, Any] = {f"module.backbone.{k}": v for k, v in mavl_backbone.state_dict().items()}
    mavl_sd["module.pool.positional_embedding"] = torch.randn(14 * 14 + 1, 1024) * 0.02
    for proj_name in ("q_proj", "k_proj", "v_proj"):
        mavl_sd[f"module.pool.{proj_name}.weight"] = torch.randn(1024, 1024) * 0.02
        mavl_sd[f"module.pool.{proj_name}.bias"] = torch.zeros(1024)
    mavl_sd["module.pool.c_proj.weight"] = torch.randn(256, 1024) * 0.02
    mavl_sd["module.pool.c_proj.bias"] = torch.zeros(256)
    mavl_ckpt = tmp_path / "checkpoint_full_46.pth"
    torch.save({"model": mavl_sd}, mavl_ckpt)

    mavl_encode = models.build_extractor("mavl", device="cpu", checkpoints={"mavl": str(mavl_ckpt)})
    mavl_out = mavl_encode(dummy_imgs)
    assert mavl_out.shape == (2, 256)
    assert np.isfinite(mavl_out).all()

    # 3) CheXzero OpenAI CLIP ViT-B/32 QuickGELU schema (rajpurkarlab/CheXzero)
    open_clip = pytest.importorskip("open_clip")
    clip_model, _, _ = open_clip.create_model_and_transforms("ViT-B-32-quickgelu", pretrained=None)
    chexzero_ckpt = tmp_path / "best_64_5e-05_original_22000_0.864.pt"
    torch.save(clip_model.state_dict(), chexzero_ckpt)

    chexzero_encode = models.build_extractor("chexzero", device="cpu", checkpoints={"chexzero": str(chexzero_ckpt)})
    chexzero_out = chexzero_encode(dummy_imgs)
    assert chexzero_out.shape == (2, 512)
    assert np.isfinite(chexzero_out).all()

    # 4) MedGemma 2 (Gemma 4 vision_tower + embed_vision variable soft-token split & mean-pool)
    import types

    transformers = pytest.importorskip("transformers")

    class _FakeGemma4Processor:
        def __call__(self, images, return_tensors="pt"):
            bsz = len(images)
            # Simulate max_patches=36, pooling_kernel_size=3 -> 4 soft tokens max; img0 has 36 valid (4 tokens), img1 has 18 valid (2 tokens).
            pv = torch.randn(bsz, 36, 768)
            pos = torch.full((bsz, 36, 2), -1, dtype=torch.long)
            pos[0, :36] = 1
            pos[1, :18] = 1
            return {"pixel_values": pv, "image_position_ids": pos}

    class _FakeGemma4VisionTower(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(768, 32)

        def forward(self, pixel_values, pixel_position_ids):
            # Mirror Gemma4VisionModel: flatten valid pooled soft tokens across the batch (4 + 2 = 6 tokens).
            non_pad = (pixel_position_ids != -1).all(dim=-1)
            counts = (non_pad.sum(dim=-1) // 9).tolist()
            chunks = [self.proj(pixel_values[i, :c]) for i, c in enumerate(counts)]
            return types.SimpleNamespace(last_hidden_state=torch.cat(chunks, dim=0))

    class _FakeGemma4EmbedVision(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding_projection = nn.Linear(32, 64, bias=False)

        def forward(self, inputs_embeds):
            return self.embedding_projection(inputs_embeds)

    class _FakeGemma4FullModel:
        def __init__(self):
            self.config = types.SimpleNamespace(vision_config=types.SimpleNamespace(pooling_kernel_size=3))
            self.model = types.SimpleNamespace(
                vision_tower=_FakeGemma4VisionTower(),
                embed_vision=_FakeGemma4EmbedVision(),
                language_model="large-llm-stripped-on-cpu",
            )

    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", classmethod(lambda cls, *a, **k: _FakeGemma4Processor()))
    monkeypatch.setattr(transformers.AutoImageProcessor, "from_pretrained", classmethod(lambda cls, *a, **k: _FakeGemma4Processor()))
    monkeypatch.setattr(
        transformers.AutoModelForImageTextToText,
        "from_pretrained",
        classmethod(lambda cls, *a, **k: _FakeGemma4FullModel()),
    )
    mg2_encode = models.build_extractor("medgemma2", device="cpu", hf_token="hf_dummy")
    mg2_out = mg2_encode(dummy_imgs)
    assert mg2_out.shape == (2, 64)
    assert np.isfinite(mg2_out).all()


def test_analysis_detects_condition_sex_laterality_certainty_zones_and_writes_report(tmp_path: Path):
    rng = np.random.default_rng(7)
    dim = 32
    records: list[metadata.StudyMetadata] = []
    vectors: list[np.ndarray] = []

    # Construct 120 synthetic ZA studies whose embeddings encode condition, sex, laterality, and certainty
    # along distinct orthogonal subspaces so our thesis scorecard must detect strong separation.
    cond_axes = {"normal": 0, "tuberculosis": 1, "silicosis": 2, "pneumonia": 3, "fibrosis": 4}
    lat_axes = {"left": 8, "right": 9, "bilateral": 10}
    cert_axes = {"definite": 12, "probable": 13, "possible": 14}
    sex_axis = 16
    loc_axes = {"upper zone": 18, "mid zone": 19, "lower zone": 20}
    desc_axes = {"consolidation": 22, "reticular": 23, "nodular": 24}

    idx = 0
    # 40 normal studies (20 M, 20 F)
    for i in range(40):
        sex = "M" if i < 20 else "F"
        entry = {"filename": f"n_{idx:03d}.png", "sha256": f"{idx:064x}", "country": "ZA", "sex": sex,
                 "acquisition_date": "2026-09-10" if i % 2 == 0 else "2026-10-10",
                 "findings": [{"condition": "normal", "certainty": "definite"}]}
        records.append(metadata.parse_study_metadata(entry, token=f"{idx:032x}"))
        v = rng.normal(0.0, 0.2, size=dim)
        v[cond_axes["normal"]] += 2.5
        v[sex_axis] += 2.0 if sex == "M" else -2.0
        vectors.append(v)
        idx += 1

    # 80 diseased studies across the 4 conditions + co-occurring, varying laterality, certainty, location, descriptor, sex
    diseased_specs = [
        ("tuberculosis", "left", "definite", "upper zone", "consolidation"),
        ("tuberculosis", "bilateral", "probable", "upper zone", "consolidation"),
        ("silicosis", "bilateral", "definite", "mid zone", "reticular"),
        ("silicosis", "left", "probable", "upper zone", "reticular"),
        ("pneumonia", "right", "definite", "lower zone", "consolidation"),
        ("pneumonia", "left", "possible", "lower zone", "nodular"),
        ("fibrosis", "bilateral", "definite", "mid zone", "reticular"),
        ("fibrosis", "right", "probable", "lower zone", "nodular"),
    ]
    for rep in range(10):
        for cond, lat, cert, loc, desc in diseased_specs:
            sex = "M" if rep % 2 == 0 else "F"
            entry = {
                "filename": f"d_{idx:03d}.png",
                "sha256": f"{idx:064x}",
                "country": "ZA",
                "sex": sex,
                "acquisition_date": "2026-09-15" if rep < 5 else "2026-10-15",
                "findings": [{"condition": cond, "descriptors": [desc], "laterality": lat, "location": loc, "certainty": cert}],
            }
            records.append(metadata.parse_study_metadata(entry, token=f"{idx:032x}"))
            v = rng.normal(0.0, 0.2, size=dim)
            v[cond_axes[cond]] += 2.5
            v[lat_axes[lat]] += 2.0
            v[cert_axes[cert]] += 2.0
            v[loc_axes[loc]] += 1.8
            v[desc_axes[desc]] += 1.8
            v[sex_axis] += 2.0 if sex == "M" else -2.0
            vectors.append(v)
            idx += 1

    X = np.stack(vectors, axis=0).astype(np.float32)
    res = analysis.analyze_model_embeddings("rad_dino", X, records, perplexity=15.0, knn_k=7, seed=42)

    assert res.dim == dim and res.n_studies == 120
    assert res.coords_2d.shape == (120, 2)
    # High-D linear probes must detect strong zone separation for every thesis factor!
    assert res.factors["condition_primary"]["linear_probe"]["macro_auroc"] > 0.95
    assert res.factors["sex_normal_only"]["linear_probe"]["macro_auroc"] > 0.95
    assert res.factors["laterality_diseased"]["linear_probe"]["macro_auroc"] > 0.95
    assert res.factors["certainty_diseased"]["linear_probe"]["macro_auroc"] > 0.90
    assert res.factors["location_diseased"]["linear_probe"]["macro_auroc"] > 0.90
    assert res.factors["descriptor_diseased"]["linear_probe"]["macro_auroc"] > 0.90
    assert res.factors["sex_normal_only"]["verdict"] == "strong_separation"
    # Acquisition month was orthogonal random noise -> weak_or_mixed!
    assert res.factors["acquisition_month"]["linear_probe"]["macro_auroc"] < 0.70

    # Test CLI `--stage analyze --no-plots` end-to-end on cached metadata + embeddings.
    out_dir = tmp_path / "eda_out"
    metadata.write_metadata_jsonl(records, out_dir / "cache" / "metadata.jsonl")
    modal_worker.save_embedding_npz(out_dir / "embeddings" / "rad_dino.npz", X, [r.token for r in records])
    rc = cli.main(["--stage", "analyze", "--out-dir", str(out_dir), "--models", "rad_dino", "--no-plots", "--perplexity", "15"])
    assert rc == 0
    assert (out_dir / "metrics.json").is_file()
    assert (out_dir / "eda_report.md").is_file()
    report_text = (out_dir / "eda_report.md").read_text(encoding="utf-8")
    assert "Thesis Scorecard" in report_text
    assert "Sex M/F (Normal-Only)" in report_text

    # When seaborn is available (e.g. via `uv run --with seaborn`), verify all Seaborn PNG plots render cleanly.
    try:
        import seaborn  # noqa: F401
    except ImportError:
        return
    created = plots.render_all_plots([res], records, out_dir / "plots")
    assert len(created) >= 7
    for p in created:
        assert p.is_file() and p.stat().st_size > 1000
        assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
