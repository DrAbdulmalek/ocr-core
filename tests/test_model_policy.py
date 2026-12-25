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


def test_jina_local_only_cache_miss_fails_closed(monkeypatch, tmp_path):
    calls = []
    _install_transformer_stubs(monkeypatch, calls)
    from ocr_core.engines.jina_vlm import JinaVLMEngine

    engine = JinaVLMEngine(device="cpu", cache_dir=tmp_path)
    with pytest.raises(ModelArtifactMissingError):
        engine._ensure_loaded()

    assert calls
    assert all(kwargs.get("local_files_only") is True for _, kwargs in calls)
    assert all(kwargs.get("trust_remote_code") is True for _, kwargs in calls)


def test_jina_remote_requires_both_explicit_policy_and_authorization(monkeypatch):
    calls = []
    _install_transformer_stubs(monkeypatch, calls, fail_local=False)
    from ocr_core.engines.jina_vlm import JinaVLMEngine

    engine = JinaVLMEngine(
        device="cpu",
        policy=EXPLICIT_REMOTE,
        remote_authorized=True,
    )
    engine._ensure_loaded()
    assert engine._model is not None
    assert len(calls) == 2
    assert all("local_files_only" not in kwargs for _, kwargs in calls)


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
