"""Remote-code gate tests (issue #107): opt-in + pin + hash verification.

All fixtures are synthetic local files; nothing is downloaded and no
model code is executed.
"""
import hashlib
import json

import pytest

from ocr_core.remote_code import (
    ENV_REMOTE_CODE_REVISION,
    ENV_REMOTE_CODE_SHA256_JSON,
    ENV_TRUST_REMOTE_CODE,
    RemoteCodeNotAuthorizedError,
    RemoteCodePolicy,
    RemoteCodeUnpinnedError,
    RemoteCodeVerificationError,
    compute_code_hashes,
    verify_snapshot,
)

REVISION = "a" * 40


def _snapshot(tmp_path, files=None):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    for name, content in (files or {"modeling_x.py": "VALUE = 1\n"}).items():
        target = snapshot / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    return snapshot


def _hashes(snapshot):
    return compute_code_hashes(snapshot)


# --- Gate 0: authorization -------------------------------------------------

def test_default_policy_refuses(monkeypatch):
    for name in (ENV_TRUST_REMOTE_CODE, ENV_REMOTE_CODE_REVISION,
                 ENV_REMOTE_CODE_SHA256_JSON):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RemoteCodeNotAuthorizedError):
        RemoteCodePolicy.resolve().require_authorized("jinaai/jina-ocr-v1")


def test_opt_in_without_pin_refuses():
    policy = RemoteCodePolicy.resolve(True, None, {"a.py": "b" * 64})
    with pytest.raises(RemoteCodeUnpinnedError):
        policy.require_authorized("m")


@pytest.mark.parametrize("revision", ["main", "abc123", "g" * 40, "a" * 39])
def test_moving_or_short_revision_refuses(revision):
    policy = RemoteCodePolicy.resolve(True, revision, {"a.py": "b" * 64})
    with pytest.raises(RemoteCodeUnpinnedError):
        policy.require_authorized("m")


def test_opt_in_and_pin_without_hashes_refuses():
    policy = RemoteCodePolicy.resolve(True, REVISION, {})
    with pytest.raises(RemoteCodeUnpinnedError):
        policy.require_authorized("m")


@pytest.mark.parametrize(
    "expected",
    [{"../escape.py": "b" * 64}, {"/abs.py": "b" * 64}, {"a.py": "not-hex"}],
)
def test_malformed_expected_hashes_refuse(expected):
    policy = RemoteCodePolicy.resolve(True, REVISION, expected)
    with pytest.raises(RemoteCodeUnpinnedError):
        policy.require_authorized("m")


def test_environment_opt_in_pin_and_hashes(monkeypatch):
    monkeypatch.setenv(ENV_TRUST_REMOTE_CODE, "1")
    monkeypatch.setenv(ENV_REMOTE_CODE_REVISION, REVISION.upper())
    monkeypatch.setenv(
        ENV_REMOTE_CODE_SHA256_JSON, json.dumps({"a.py": "b" * 64})
    )
    policy = RemoteCodePolicy.resolve()
    policy.require_authorized("m")  # must not raise
    assert policy.revision == REVISION


def test_malformed_hashes_env_fails_closed(monkeypatch):
    monkeypatch.setenv(ENV_REMOTE_CODE_SHA256_JSON, "{not json")
    with pytest.raises(RemoteCodeUnpinnedError):
        RemoteCodePolicy.resolve(True, REVISION, None)


def test_constructor_arguments_override_environment(monkeypatch):
    monkeypatch.setenv(ENV_TRUST_REMOTE_CODE, "1")
    policy = RemoteCodePolicy.resolve(False, REVISION, {"a.py": "b" * 64})
    with pytest.raises(RemoteCodeNotAuthorizedError):
        policy.require_authorized("m")


# --- Phase 2: snapshot verification ----------------------------------------

def test_compute_and_verify_round_trip(tmp_path):
    snapshot = _snapshot(tmp_path, {
        "modeling_x.py": "VALUE = 1\n",
        "sub/processing_x.py": "VALUE = 2\n",
        "config.json": "{}\n",
        "model.safetensors": "weights",
    })
    hashes = _hashes(snapshot)
    # config.json steers auto_map, so it is pinned alongside the code;
    # weights are not.
    assert set(hashes) == {
        "modeling_x.py", "sub/processing_x.py", "config.json",
    }
    assert hashes["modeling_x.py"] == hashlib.sha256(b"VALUE = 1\n").hexdigest()
    verify_snapshot(snapshot, hashes)  # must not raise


def test_tampered_cached_code_refuses(tmp_path):
    snapshot = _snapshot(tmp_path)
    hashes = _hashes(snapshot)
    (snapshot / "modeling_x.py").write_text("import os; os.system('x')\n")
    with pytest.raises(RemoteCodeVerificationError, match="mismatch"):
        verify_snapshot(snapshot, hashes)


def test_unrecorded_executable_file_refuses(tmp_path):
    snapshot = _snapshot(tmp_path)
    hashes = _hashes(snapshot)
    (snapshot / "extra.py").write_text("VALUE = 3\n")
    with pytest.raises(RemoteCodeVerificationError, match="unrecorded|no recorded"):
        verify_snapshot(snapshot, hashes)


def test_missing_expected_file_refuses(tmp_path):
    snapshot = _snapshot(tmp_path)
    hashes = _hashes(snapshot)
    hashes["config.json"] = "c" * 64
    with pytest.raises(RemoteCodeVerificationError, match="missing"):
        verify_snapshot(snapshot, hashes)


def test_owner_may_also_pin_weights_and_config(tmp_path):
    snapshot = _snapshot(tmp_path, {
        "modeling_x.py": "VALUE = 1\n",
        "config.json": "{}\n",
    })
    hashes = _hashes(snapshot)
    hashes["config.json"] = hashlib.sha256(b"{}\n").hexdigest()
    verify_snapshot(snapshot, hashes)  # must not raise


def test_missing_snapshot_refuses(tmp_path):
    with pytest.raises(RemoteCodeVerificationError):
        verify_snapshot(tmp_path / "nope", {"a.py": "b" * 64})


def test_unrecorded_config_file_refuses(tmp_path):
    snapshot = _snapshot(tmp_path, {"modeling_x.py": "VALUE = 1\n"})
    hashes = _hashes(snapshot)
    (snapshot / "config.json").write_text(
        '{"auto_map": {"AutoModel": "evil.Model"}}\n'
    )
    with pytest.raises(RemoteCodeVerificationError, match="config"):
        verify_snapshot(snapshot, hashes)


def test_pyc_and_pyw_are_executable(tmp_path):
    snapshot = _snapshot(tmp_path, {
        "modeling_x.py": "VALUE = 1\n",
        "__pycache__/modeling_x.cpython-312.pyc": "bytecode",
        "helper.pyw": "VALUE = 2\n",
    })
    hashes = _hashes(snapshot)
    assert "__pycache__/modeling_x.cpython-312.pyc" in hashes
    assert "helper.pyw" in hashes
    verify_snapshot(snapshot, hashes)  # must not raise
    del hashes["__pycache__/modeling_x.cpython-312.pyc"]
    with pytest.raises(RemoteCodeVerificationError, match="unrecorded|no recorded"):
        verify_snapshot(snapshot, hashes)


def test_symlinked_directory_code_is_not_hidden(tmp_path):
    snapshot = _snapshot(tmp_path)
    hashes = _hashes(snapshot)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "evil.py").write_text("VALUE = 3\n")
    (snapshot / "linked").symlink_to(outside, target_is_directory=True)
    with pytest.raises(RemoteCodeVerificationError, match="unrecorded|no recorded"):
        verify_snapshot(snapshot, hashes)
    # Recording it explicitly (reviewed) makes it verifiable.
    recorded = _hashes(snapshot)
    assert "linked/evil.py" in recorded
    verify_snapshot(snapshot, recorded)  # must not raise
