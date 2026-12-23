from __future__ import annotations

import base64
import hashlib
import importlib.util
import subprocess
import sys
import zipfile
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import Final, Literal, Protocol, cast

import pytest


class _CommandRunner(Protocol):
    def __call__(
        self,
        command: tuple[str, ...],
        *,
        check: bool,
        capture_output: bool,
        text: bool,
    ) -> subprocess.CompletedProcess[str]: ...


class _VerifierModule(Protocol):
    main: Callable[
        [
            Sequence[str] | None,
            Mapping[str, str] | None,
            Callable[[Path], ModuleType | None],
            _CommandRunner,
        ],
        int,
    ]


_REPO_ROOT: Final = Path(__file__).resolve().parents[3]
_MODULE_PATH: Final = _REPO_ROOT / ".github" / "scripts" / "verify_linux_native_wheel.py"
_SPEC: Final = importlib.util.spec_from_file_location("verify_linux_native_wheel", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_LOADED_VERIFIER: Final = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _LOADED_VERIFIER
_SPEC.loader.exec_module(_LOADED_VERIFIER)
verifier: Final = cast(_VerifierModule, _LOADED_VERIFIER)

_EXPECTED_TAG: Final = "cp310-abi3-linux_x86_64"
_GATEWAY_TAG: Final = "cp310-abi3-manylinux_2_39_x86_64"
_NATIVE_MEMBER: Final = "litellm/rust_bridge/_native.abi3.so"
_DIST_INFO: Final = "litellm-1.100.0.dist-info"
_ArchiveFault = Literal[
    "unsafe-path",
    "wrong-name",
    "wrong-version",
    "synthetic-version",
    "pure-wheel",
    "missing-record-entry",
    "self-hashed-record",
]


def _write_wheel(
    tmp_path: Path,
    *,
    filename_tag: str,
    metadata_tags: tuple[str, ...] | None = (_EXPECTED_TAG,),
    dist_info: str = _DIST_INFO,
    duplicate_wheel: bool = False,
    native_bytes: bytes = b"synthetic native extension",
    corrupt_record: bool = False,
    archive_fault: _ArchiveFault | None = None,
) -> Path:
    version: Final = "0.0.0" if archive_fault == "synthetic-version" else "1.100.0"
    wheel: Final = tmp_path / f"litellm-{version}-{filename_tag}.whl"
    metadata_dir: Final = "litellm-0.0.0.dist-info" if archive_fault == "synthetic-version" else dist_info
    project_name: Final = "not-litellm" if archive_fault == "wrong-name" else "litellm"
    metadata_version: Final = "1.100.1" if archive_fault == "wrong-version" else version
    metadata: Final = f"Metadata-Version: 2.1\nName: {project_name}\nVersion: {metadata_version}\n".encode()
    purelib: Final = "true" if archive_fault == "pure-wheel" else "false"
    wheel_metadata: Final = (
        f"Wheel-Version: 1.0\nGenerator: regression-test\nRoot-Is-Purelib: {purelib}\n"
        + "".join(f"Tag: {tag}\n" for tag in (metadata_tags or ()))
    ).encode()
    members: Final = (
        ((_NATIVE_MEMBER, native_bytes), (f"{metadata_dir}/METADATA", metadata))
        + (((f"{metadata_dir}/WHEEL", wheel_metadata),) if metadata_tags is not None else ())
        + ((("litellm/../unsafe-path.py", b"fixture"),) if archive_fault == "unsafe-path" else ())
    )
    record: Final = f"{metadata_dir}/RECORD"
    rows: Final = tuple(
        f"{name},sha256={base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('=')},{len(data)}\n"
        for name, data in members
    )
    record_rows: Final = rows[:-1] if archive_fault == "missing-record-entry" else rows
    self_entry: Final = f"{record},sha256={'A' * 43},1\n" if archive_fault == "self-hashed-record" else f"{record},,\n"
    with zipfile.ZipFile(wheel, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in members:
            archive.writestr(
                name,
                data[:-1] + bytes((data[-1] ^ 1,)) if corrupt_record and name == _NATIVE_MEMBER else data,
            )
        archive.writestr(record, "".join(record_rows) + self_entry)
        if duplicate_wheel:
            archive.writestr(f"{metadata_dir}/WHEEL", wheel_metadata)
    return wheel


def _fake_subprocess_run(
    command: tuple[str, ...],
    *,
    check: bool,
    capture_output: bool,
    text: bool,
    shared_libraries: tuple[str, ...] = ("libc.so.6",),
) -> subprocess.CompletedProcess[str]:
    assert check and capture_output and text
    if command == ("rustc", "--version"):
        return subprocess.CompletedProcess(command, 0, stdout="rustc 1.98.0 (regression-test)\n", stderr="")
    if "--sections" in command:
        return subprocess.CompletedProcess(command, 0, stdout="[ 1] .text PROGBITS\n", stderr="")
    if "--dyn-syms" in command:
        return subprocess.CompletedProcess(command, 0, stdout="PyInit__native\n", stderr="")
    if "--dynamic" in command:
        needed: Final = "".join(f" 0x01 (NEEDED) Shared library: [{library}]\n" for library in shared_libraries)
        return subprocess.CompletedProcess(command, 0, stdout=needed, stderr="")
    raise AssertionError(f"unexpected subprocess command: {command}")


class _NativeModuleWithPanicHook(ModuleType):
    def _panic_for_test(self) -> None:
        return None


def _run_verifier(
    wheel: Path,
    *,
    exposes_panic: bool = False,
    gateway_profile: str | None = None,
    shared_libraries: tuple[str, ...] = ("libc.so.6",),
) -> int:
    native_module: Final = (
        _NativeModuleWithPanicHook("litellm.rust_bridge._native")
        if exposes_panic
        else ModuleType("litellm.rust_bridge._native")
    )

    def _fake_load_native_module(_: Path) -> ModuleType:
        return native_module

    environment: Final = MappingProxyType({"GITHUB_STEP_SUMMARY": str(wheel.parent / "summary.md")})
    return verifier.main(
        (str(_MODULE_PATH), str(wheel)) + (("--gateway-profile", gateway_profile) if gateway_profile else ()),
        environment,
        _fake_load_native_module,
        partial(_fake_subprocess_run, shared_libraries=shared_libraries),
    )


def test_accepts_expected_release_wheel_tags(tmp_path: Path) -> None:
    wheel: Final = _write_wheel(tmp_path, filename_tag=_EXPECTED_TAG)

    assert _run_verifier(wheel) == 0


@pytest.mark.parametrize("profile", ("release", "validation"))
def test_gateway_wheel_accepts_wolfi_tags_and_reports_profile(tmp_path: Path, profile: str) -> None:
    wheel: Final = _write_wheel(tmp_path, filename_tag=_GATEWAY_TAG, metadata_tags=(_GATEWAY_TAG,))

    assert _run_verifier(wheel, gateway_profile=profile) == 0
    assert f"| Cargo profile | `{profile}` |" in (tmp_path / "summary.md").read_text()


@pytest.mark.parametrize(
    ("profile", "size", "expected_status", "expected_limit"),
    (
        ("validation", 56_000_000, 0, 64),
        ("validation", 64_000_001, 1, 64),
        ("release", 56_000_000, 1, 48),
        (None, 56_000_000, 1, 48),
    ),
)
def test_wheel_native_size_limit_depends_on_the_profile(
    tmp_path: Path, profile: str | None, size: int, expected_status: int, expected_limit: int
) -> None:
    tag: Final = _GATEWAY_TAG if profile else _EXPECTED_TAG
    wheel: Final = _write_wheel(tmp_path, filename_tag=tag, metadata_tags=(tag,), native_bytes=b"\0" * size)

    assert _run_verifier(wheel, gateway_profile=profile) == expected_status
    assert f"Native extension does not exceed {expected_limit} MB" in (tmp_path / "summary.md").read_text()


def test_ubuntu_wheel_check_does_not_accept_wolfi_tags(tmp_path: Path) -> None:
    wheel: Final = _write_wheel(tmp_path, filename_tag=_GATEWAY_TAG, metadata_tags=(_GATEWAY_TAG,))

    assert _run_verifier(wheel) == 1


def test_gateway_wheel_rejects_content_that_does_not_match_record(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    wheel: Final = _write_wheel(tmp_path, filename_tag=_GATEWAY_TAG, metadata_tags=(_GATEWAY_TAG,), corrupt_record=True)

    assert _run_verifier(wheel, gateway_profile="validation") == 1
    assert f"RECORD mismatch for {_NATIVE_MEMBER}" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("libraries", "error"),
    (
        (("libc.so.6", "libbuilder.so"), "unexpected Wolfi native shared libraries: libbuilder.so, libc.so.6"),
        (("libgcc_s.so.1",), "unexpected Wolfi native shared libraries: libgcc_s.so.1"),
        (("libc.so.6", "libgcc_s.so.1"), ""),
    ),
    ids=("unexpected-library", "missing-libc", "supported-libraries"),
)
def test_gateway_wheel_requires_only_wolfi_system_libraries(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], libraries: tuple[str, ...], error: str
) -> None:
    wheel: Final = _write_wheel(tmp_path, filename_tag=_GATEWAY_TAG, metadata_tags=(_GATEWAY_TAG,))

    assert _run_verifier(wheel, gateway_profile="validation", shared_libraries=libraries) == (1 if error else 0)
    assert capsys.readouterr().err.strip() == error


@pytest.mark.parametrize(
    ("fault", "error"),
    (
        ("unsafe-path", "gateway wheel contains an unsafe archive path"),
        ("wrong-name", "gateway wheel METADATA must identify the full LiteLLM package and match the filename"),
        ("wrong-version", "gateway wheel METADATA must identify the full LiteLLM package and match the filename"),
        ("synthetic-version", "gateway wheel METADATA must identify the full LiteLLM package and match the filename"),
        ("pure-wheel", "gateway wheel must declare Wheel-Version 1.0 and Root-Is-Purelib false"),
        ("missing-record-entry", "gateway wheel RECORD must list each file exactly once"),
        ("self-hashed-record", "gateway wheel RECORD must not contain its own hash or size"),
    ),
    ids=(
        "unsafe-path",
        "wrong-name",
        "wrong-version",
        "synthetic-version",
        "pure-wheel",
        "missing-record-entry",
        "self-hashed-record",
    ),
)
def test_gateway_archive_rejects_invalid_metadata_or_record(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], fault: _ArchiveFault, error: str
) -> None:
    wheel: Final = _write_wheel(tmp_path, filename_tag=_GATEWAY_TAG, metadata_tags=(_GATEWAY_TAG,), archive_fault=fault)

    assert _run_verifier(wheel, gateway_profile="validation") == 1
    assert capsys.readouterr().err.strip() == error


def test_rejects_cp312_version_specific_wheel(tmp_path: Path) -> None:
    tag: Final = "cp312-cp312-linux_x86_64"
    wheel: Final = _write_wheel(tmp_path, filename_tag=tag, metadata_tags=(tag,))

    assert _run_verifier(wheel) == 1


def test_rejects_non_linux_platform_tag(tmp_path: Path) -> None:
    tag: Final = "cp310-abi3-win_amd64"
    wheel: Final = _write_wheel(tmp_path, filename_tag=tag, metadata_tags=(tag,))

    assert _run_verifier(wheel) == 1


@pytest.mark.parametrize(
    "metadata_tags",
    (None, ("cp312-cp312-linux_x86_64",)),
    ids=("missing", "mismatched"),
)
def test_rejects_missing_or_mismatched_wheel_metadata_tag(
    tmp_path: Path,
    metadata_tags: tuple[str, ...] | None,
) -> None:
    wheel: Final = _write_wheel(tmp_path, filename_tag=_EXPECTED_TAG, metadata_tags=metadata_tags)

    assert _run_verifier(wheel) == 1


def test_rejects_wheel_metadata_from_wrong_dist_info_directory(
    tmp_path: Path,
) -> None:
    wheel: Final = _write_wheel(
        tmp_path,
        filename_tag=_EXPECTED_TAG,
        dist_info="decoy-1.0.0.dist-info",
    )

    assert _run_verifier(wheel) == 1


def test_rejects_duplicate_wheel_metadata_tags(tmp_path: Path) -> None:
    wheel: Final = _write_wheel(
        tmp_path,
        filename_tag=_EXPECTED_TAG,
        metadata_tags=(_EXPECTED_TAG, _EXPECTED_TAG),
    )

    assert _run_verifier(wheel) == 1


def test_rejects_duplicate_wheel_metadata_file(tmp_path: Path) -> None:
    with pytest.warns(UserWarning, match="Duplicate name"):
        wheel: Final = _write_wheel(
            tmp_path,
            filename_tag=_EXPECTED_TAG,
            duplicate_wheel=True,
        )

    assert _run_verifier(wheel) == 1


def test_rejects_production_module_exposing_panic_hook(tmp_path: Path) -> None:
    wheel: Final = _write_wheel(tmp_path, filename_tag=_EXPECTED_TAG)

    assert _run_verifier(wheel, exposes_panic=True) == 1


@pytest.mark.parametrize("embedded", (False, True))
def test_vocabulary_is_packaged_once(tmp_path: Path, embedded: bool) -> None:
    ranks: Final = b"AA== 0\nAQ== 1\nAg== 2\n"
    wheel: Final = _write_wheel(
        tmp_path,
        filename_tag=_EXPECTED_TAG,
        native_bytes=b"native engine" + (ranks if embedded else b""),
    )
    with zipfile.ZipFile(wheel, "a") as archive:
        archive.writestr("litellm/litellm_core_utils/tokenizers/" + "a" * 40, ranks)

    assert _run_verifier(wheel) == (1 if embedded else 0)
