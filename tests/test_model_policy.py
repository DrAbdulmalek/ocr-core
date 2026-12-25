"""Model access policy and Jina offline-loading regression tests."""
import subprocess
import sys
import types
from pathlib import Path

import pytest

from ocr_core.model_policy import (
    ENV_AUTHORIZED,
    ENV_POLICY,
    EXPLICIT_REMOTE,
    LOCAL_ONLY,
    REMOTE_DISABLED,
    ModelAccessPolicy,
    ModelArtifactMissingError,
)


def test_policy_defaults_to_local_only():
    policy = ModelAccessPolicy.resolve()
    assert policy.mode == LOCAL_ONLY
    assert policy.allows_remote() is False


@pytest.mark.parametrize(
    ("mode", "authorized", "expected"),
    [
        (LOCAL_ONLY, True, False),
        (EXPLICIT_REMOTE, False, False),
        (EXPLICIT_REMOTE, True, True),
        (REMOTE_DISABLED, True, False),
    ],
)
def test_policy_authorization_matrix(mode, authorized, expected):
    assert ModelAccessPolicy.resolve(mode, authorized).allows_remote() is expected


def test_policy_environment_and_argument_precedence(monkeypatch):
    monkeypatch.setenv(ENV_POLICY, EXPLICIT_REMOTE)
    monkeypatch.setenv(ENV_AUTHORIZED, "true")
    assert ModelAccessPolicy.resolve().allows_remote()
    assert not ModelAccessPolicy.resolve(LOCAL_ONLY, None).allows_remote()


def test_unknown_policy_fails_closed():
    with pytest.raises(ValueError):
        ModelAccessPolicy.resolve("REMOTE_MAYBE", True)


def test_importing_core_registry_and_jina_modules_does_not_import_heavy_dependencies():
    src_root = str(Path(__file__).resolve().parents[1] / "src")
    code = (
        f"import sys; sys.path.insert(0, {src_root!r}); "
        "import ocr_core; "
        "import ocr_core.engines.registry; "
        "import ocr_core.engines.jina_adapter; "
        "import ocr_core.engines.jina_vlm; "
        "import ocr_core.preprocess.word_detector; "
        "blocked = ('torch', 'transformers', 'huggingface_hub', 'onnxruntime'); "
        "leaked = [name for name in blocked if name in sys.modules]; "
        "assert not leaked, leaked"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


class _FakeModel:
    def to(self, device):
        return self

    def eval(self):
        return self


def _install_transformer_stubs(monkeypatch, calls, fail_local=True):
    torch_stub = types.ModuleType("torch")
    torch_stub.bfloat16 = "bfloat16"
    torch_stub.cuda = types.SimpleNamespace(is_available=lambda: False)
    transformers_stub = types.ModuleType("transformers")

    class Processor:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            calls.append(("processor", kwargs.copy()))
            if kwargs.get("local_files_only") and fail_local:
                raise OSError("synthetic local cache miss")
            return object()

    class Model:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            calls.append(("model", kwargs.copy()))
            if kwargs.get("local_files_only") and fail_local:
                raise OSError("synthetic local cache miss")
            return _FakeModel()

    transformers_stub.AutoProcessor = Processor
    transformers_stub.AutoModelForCausalLM = Model
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    monkeypatch.setitem(sys.modules, "transformers", transformers_stub)
    return transformers_stub


def _synthetic_snapshot(tmp_path):
    """Snapshot dir with one synthetic code file + its recorded hash."""
    import hashlib

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir(exist_ok=True)
    code = b"VALUE = 1\n"
    (snapshot / "modeling_synthetic.py").write_bytes(code)
    hashes = {"modeling_synthetic.py": hashlib.sha256(code).hexdigest()}
    return snapshot, hashes


def _install_hub_stub(monkeypatch, calls, snapshot=None, fail_local=True):
    hub = types.ModuleType("huggingface_hub")

    def snapshot_download(**kwargs):
        calls.append(("snapshot_download", kwargs.copy()))
        if kwargs.get("local_files_only") and fail_local:
            raise OSError("synthetic local cache miss")
        return str(snapshot)

    hub.snapshot_download = snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)


_PINNED = {
    "trust_remote_code": True,
    "remote_code_revision": "a" * 40,
}


def test_jina_local_only_cache_miss_fails_closed(monkeypatch, tmp_path):
    calls = []
    _install_transformer_stubs(monkeypatch, calls)
    _install_hub_stub(monkeypatch, calls, fail_local=True)
    _, hashes = _synthetic_snapshot(tmp_path)
    from ocr_core.engines.jina_vlm import JinaVLMEngine

    engine = JinaVLMEngine(
        device="cpu", cache_dir=tmp_path,
        expected_code_sha256=hashes, **_PINNED,
    )
    with pytest.raises(ModelArtifactMissingError):
        engine._ensure_loaded()

    # Download/resolve phase only: execution was never reached.
    assert [name for name, _ in calls] == ["snapshot_download"]
    assert calls[0][1]["local_files_only"] is True
    assert calls[0][1]["revision"] == "a" * 40


def test_jina_without_remote_code_opt_in_refuses_before_any_load(
    monkeypatch, tmp_path
):
    calls = []
    _install_transformer_stubs(monkeypatch, calls, fail_local=False)
    snapshot, _ = _synthetic_snapshot(tmp_path)
    _install_hub_stub(monkeypatch, calls, snapshot=snapshot, fail_local=False)
    from ocr_core.engines.jina_vlm import JinaVLMEngine
    from ocr_core.remote_code import RemoteCodeNotAuthorizedError

    engine = JinaVLMEngine(device="cpu", cache_dir=tmp_path)
    with pytest.raises(RemoteCodeNotAuthorizedError):
        engine._ensure_loaded()
    assert calls == []  # nothing downloaded, nothing executed


def test_jina_tampered_cached_code_refuses_before_execution(
    monkeypatch, tmp_path
):
    calls = []
    _install_transformer_stubs(monkeypatch, calls, fail_local=False)
    snapshot, hashes = _synthetic_snapshot(tmp_path)
    (snapshot / "modeling_synthetic.py").write_text("import os\n")
    _install_hub_stub(monkeypatch, calls, snapshot=snapshot, fail_local=False)
    from ocr_core.engines.jina_vlm import JinaVLMEngine
    from ocr_core.remote_code import RemoteCodeVerificationError

    engine = JinaVLMEngine(
        device="cpu", cache_dir=tmp_path,
        expected_code_sha256=hashes, **_PINNED,
    )
    with pytest.raises(RemoteCodeVerificationError):
        engine._ensure_loaded()
    assert [name for name, _ in calls] == ["snapshot_download"]


def test_jina_remote_requires_both_explicit_policy_and_authorization(
    monkeypatch, tmp_path
):
    calls = []
    _install_transformer_stubs(monkeypatch, calls, fail_local=False)
    snapshot, hashes = _synthetic_snapshot(tmp_path)
    _install_hub_stub(monkeypatch, calls, snapshot=snapshot, fail_local=False)
    from ocr_core.engines.jina_vlm import JinaVLMEngine

    engine = JinaVLMEngine(
        device="cpu",
        policy=EXPLICIT_REMOTE,
        remote_authorized=True,
        expected_code_sha256=hashes,
        **_PINNED,
    )
    engine._ensure_loaded()
    assert engine._model is not None
    # Phase 1 may download the pinned revision; phase 3 (execution)
    # is local-only even in EXPLICIT_REMOTE mode.
    assert [name for name, _ in calls] == [
        "snapshot_download", "processor", "model",
    ]
    assert calls[0][1]["local_files_only"] is False
    assert calls[0][1]["revision"] == "a" * 40
    assert all(
        kwargs.get("local_files_only") is True for _, kwargs in calls[1:]
    )
    assert all(
        kwargs.get("trust_remote_code") is True for _, kwargs in calls[1:]
    )


def test_onnx_local_only_cache_miss_never_retries_remotely(monkeypatch, tmp_path):
    calls = []
    hub = types.ModuleType("huggingface_hub")

    def download(**kwargs):
        calls.append(kwargs.copy())
        if kwargs.get("local_files_only"):
            raise OSError("synthetic cache miss")
        raise AssertionError("remote request must not be attempted")

    hub.hf_hub_download = download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    from ocr_core.preprocess.word_detector import OnnxWordDetector

    detector = OnnxWordDetector(cache_dir=tmp_path)
    with pytest.raises(ModelArtifactMissingError):
        detector._resolve_model()
    assert len(calls) == 1
    assert calls[0]["local_files_only"] is True


def test_onnx_auto_falls_back_when_local_artifact_is_missing(monkeypatch):
    calls = []
    hub = types.ModuleType("huggingface_hub")

    def download(**kwargs):
        calls.append(kwargs.copy())
        raise OSError("synthetic cache miss")

    hub.hf_hub_download = download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "onnxruntime", types.ModuleType("onnxruntime"))
    from ocr_core.preprocess.word_detector import create_detector

    detector = create_detector("auto")
    assert detector.name == "projection"
    assert len(calls) == 1 and calls[0]["local_files_only"] is True



def test_onnx_remote_resolution_requires_explicit_authorization(monkeypatch, tmp_path):
    calls = []
    hub = types.ModuleType("huggingface_hub")

    def download(**kwargs):
        calls.append(kwargs.copy())
        if kwargs.get("local_files_only"):
            raise OSError("synthetic cache miss")
        return str(tmp_path / "model.onnx")

    hub.hf_hub_download = download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    from ocr_core.preprocess.word_detector import OnnxWordDetector

    detector = OnnxWordDetector(
        cache_dir=tmp_path,
        policy=EXPLICIT_REMOTE,
        remote_authorized=True,
    )
    assert detector._resolve_model() == tmp_path / "model.onnx"
    assert [call.get("local_files_only", False) for call in calls] == [True, False]
