"""
Static checks on docker/Dockerfile.non_root.

The non_root image is intended for deployment into hardened Kubernetes
clusters where `securityContext.runAsNonRoot: true` is enforced. The
kubelet validates non-root status by parsing the image's USER field as
an integer — a string name like "nobody" is rejected with
CreateContainerConfigError because the kubelet cannot resolve
/etc/passwd inside the image at admission time.
"""

import itertools
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import pytest

DOCKERFILE_PATH = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "docker",
    "Dockerfile.non_root",
)
REPO_ROOT: Final = Path(__file__).resolve().parents[2]
SCRIPT_PATH_RE: Final = re.compile(r"(?<![\w./-])(?:\./|/app/)?(docker/[\w.-]+\.sh)(?![\w.~-])")
PINNED_APK_PACKAGE_RE: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]*=[0-9][0-9A-Za-z._+~]*-r[0-9]+")
PINNED_APK_ADD: Final = ("apk", "add", "--no-cache")
CONTINUATION_RE: Final = re.compile(r"\\[ \t]*\n")
COMMAND_SEPARATORS: Final = frozenset({"&&", "};"})


def _final_user_directive(dockerfile_text: str) -> str:
    """Return the value of the last `USER` directive in the file."""
    matches = re.findall(r"^USER\s+(\S+)\s*$", dockerfile_text, re.MULTILINE)
    assert matches, "Dockerfile.non_root has no USER directive"
    return matches[-1]


@pytest.mark.skipif(
    not os.path.exists(DOCKERFILE_PATH),
    reason="Dockerfile.non_root not present in this checkout",
)
def test_final_user_directive_is_numeric():
    """The runtime USER must be a numeric UID so kubelet's runAsNonRoot
    admission check (strconv.Atoi) succeeds."""
    with open(DOCKERFILE_PATH, "r", encoding="utf-8") as f:
        contents = f.read()

    final_user = _final_user_directive(contents)

    assert final_user.isdigit(), (
        f"Dockerfile.non_root final USER is {final_user!r}; must be a numeric UID "
        "so Kubernetes' runAsNonRoot admission check can verify non-root status. "
        "See https://kubernetes.io/docs/tasks/configure-pod-container/security-context/"
    )

    assert int(final_user) != 0, (
        f"Dockerfile.non_root final USER is {final_user} (root); the non_root image "
        "must run as a non-zero UID."
    )


def _instructions(dockerfile_text: str) -> tuple[str, ...]:
    """Drop comment and blank lines, which BuildKit skips inside a continuation, then join lines as BuildKit does."""
    code: Final = "".join(
        line for line in dockerfile_text.splitlines(keepends=True) if line.strip() and not line.lstrip().startswith("#")
    )
    return tuple(CONTINUATION_RE.sub("", code).splitlines())


def _starts_a_command(words: tuple[str, ...], index: int) -> bool:
    """A command starts a line, follows its leading RUN, `&&` or a function's `};`, or is wrapped in `fetch N LABEL`."""
    if index == 0 or (index == 1 and words[0] == "RUN") or words[index - 1] in COMMAND_SEPARATORS:
        return True
    return (
        index >= 3
        and words[index - 3] == "fetch"
        and words[index - 2].isdigit()
        and _starts_a_command(words, index - 3)
    )


def _texts_from(words: tuple[str, ...]) -> Iterator[tuple[str, ...]]:
    """The first word that names apk starts a text, which runs to the next `&&` or the end of its line, and the search
    starts again after that `&&`. A text whose apk does not start a command also holds the word before it."""
    start: Final = next((index for index, word in enumerate(words) if "apk" in word), None)
    if start is None:
        return
    first: Final = start if _starts_a_command(words, start) else start - 1
    end: Final = next((index for index in range(start, len(words)) if words[index] == "&&"), len(words))
    yield words[first:end]
    yield from _texts_from(words[end:])


def _apk_texts(dockerfile_text: str) -> tuple[tuple[str, ...], ...]:
    return tuple(
        itertools.chain.from_iterable(_texts_from(tuple(line.split())) for line in _instructions(dockerfile_text))
    )


def _is_pinned_apk_add(text: tuple[str, ...]) -> bool:
    packages: Final = text[len(PINNED_APK_ADD) :]
    return (
        text[: len(PINNED_APK_ADD)] == PINNED_APK_ADD
        and bool(packages)
        and all(PINNED_APK_PACKAGE_RE.fullmatch(package) for package in packages)
    )


def _refused(dockerfile_text: str) -> tuple[str, ...]:
    """The check reads no shell, so any other text that names apk is refused, an echoed message included."""
    return tuple(" ".join(text) for text in _apk_texts(dockerfile_text) if not _is_pinned_apk_add(text))


def _script_paths(dockerfile_text: str) -> tuple[str, ...]:
    """Each docker/<name>.sh path the Dockerfile names outside comments, as docker/, ./docker/ or /app/docker/."""
    return tuple(sorted(frozenset(SCRIPT_PATH_RE.findall("\n".join(_instructions(dockerfile_text))))))


def _refused_in_script(root: Path, path: str) -> tuple[str, ...]:
    return tuple(f"{path}: {text}" for text in _refused((root / path).read_text(encoding="utf-8")))


def _refused_with_scripts(dockerfile_text: str, root: Path) -> tuple[str, ...]:
    """The Dockerfile's refused texts, then those of each docker script it names, read the same way."""
    in_scripts: Final = itertools.chain.from_iterable(
        _refused_in_script(root, path) for path in _script_paths(dockerfile_text)
    )
    return (*_refused(dockerfile_text), *in_scripts)


def test_every_apk_text_is_an_add_of_pinned_packages() -> None:
    """The non-root Dockerfile and the docker scripts it names use apk only to `apk add --no-cache` pinned packages."""
    dockerfile_text: Final = Path(DOCKERFILE_PATH).read_text(encoding="utf-8")
    refused: Final = _refused_with_scripts(dockerfile_text, REPO_ROOT)

    assert _apk_texts(dockerfile_text), "Dockerfile.non_root names no apk"
    assert not refused, (
        "Dockerfile.non_root or a docker script it names uses apk other than in `apk add --no-cache` followed only by "
        f"name=version-rN packages, up to the next && or the end of its line once continuations are joined: {refused}"
    )


@pytest.mark.parametrize(
    ("dockerfile_text", "refused"),
    [
        pytest.param(
            "RUN apk add --no-cache curl && ./docker/build.sh",
            ("apk add --no-cache curl", "docker/build.sh: apk add curl"),
            id="the-dockerfile-then-the-script",
        ),
        pytest.param(
            "RUN ./docker/bu\\\nild.sh", ("docker/build.sh: apk add curl",), id="path-split-by-a-continuation"
        ),
        pytest.param('ENTRYPOINT ["/app/docker/build.sh"]', ("docker/build.sh: apk add curl",), id="path-in-the-image"),
        pytest.param("# docker/build.sh is not run\nRUN apk add --no-cache curl=8.24.0-r0", (), id="path-in-a-comment"),
        pytest.param("RUN cp docker/build.sh.example /tmp/build.sh", (), id="a-longer-name"),
        pytest.param("RUN cp docker/build.sh~ /tmp/build.sh", (), id="a-backup-name"),
        pytest.param("RUN /usr/local/docker/build.sh", (), id="a-path-outside-the-repository"),
        pytest.param(
            "RUN ./docker/build.sh\nUSER 65534",
            ("docker/build.sh: apk add curl",),
            id="path-at-the-end-of-an-instruction",
        ),
        pytest.param(
            "RUN X=`./docker/build.sh`", ("docker/build.sh: apk add curl",), id="path-in-a-command-substitution"
        ),
        pytest.param(
            "RUN --mount=type=bind,source=docker/build.sh,target=/tmp/build.sh sh /tmp/build.sh",
            ("docker/build.sh: apk add curl",),
            id="path-in-a-bind-mount",
        ),
    ],
)
def test_a_docker_script_the_dockerfile_names_is_read_too(
    tmp_path: Path, dockerfile_text: str, refused: tuple[str, ...]
) -> None:
    (tmp_path / "docker").mkdir()
    (tmp_path / "docker" / "build.sh").write_text("#!/bin/sh\napk add curl\n", encoding="utf-8")

    assert _refused_with_scripts(dockerfile_text, tmp_path) == refused


@pytest.mark.parametrize(
    ("dockerfile_text", "refused"),
    [
        pytest.param("RUN apk add --no-cache curl", "apk add --no-cache curl", id="unpinned"),
        pytest.param(
            "RUN fetch 300 packages apk add --no-cache curl", "apk add --no-cache curl", id="unpinned-in-a-wrapper"
        ),
        pytest.param(
            "RUN apk add --no-cache > /tmp/apk.log curl", "apk add --no-cache > /tmp/apk.log curl", id="redirect"
        ),
        pytest.param("RUN sh -ec 'apk add --no-cache curl'", "-ec 'apk add --no-cache curl'", id="shell-script"),
        pytest.param(
            "RUN bash -o pipefail -c 'apk add --no-cache curl'",
            "-c 'apk add --no-cache curl'",
            id="shell-with-options",
        ),
        pytest.param(
            "RUN sh -c ' apk add --no-cache bash=5.3-r15 && true'",
            "' apk add --no-cache bash=5.3-r15",
            id="shell-script-with-a-pinned-add",
        ),
        pytest.param(
            "RUN printf '%s\\n' curl | xargs apk add --no-cache bash=5.3-r15",
            "xargs apk add --no-cache bash=5.3-r15",
            id="arguments-from-another-command",
        ),
        pytest.param(
            "RUN apk add --no-cache \\\n    busybox=1.37.0-r0 \\\n\n    curl",
            "apk add --no-cache busybox=1.37.0-r0 curl",
            id="blank-continuation-line",
        ),
        pytest.param(
            "RUN ap\\\nk add --no-cache curl", "apk add --no-cache curl", id="command-split-by-a-continuation"
        ),
        pytest.param(
            'RUN ["apk", "add", "--no-cache", "curl"]', '["apk", "add", "--no-cache", "curl"]', id="exec-form"
        ),
        pytest.param("RUN <<EOF\napk add --no-cache curl\nEOF", "apk add --no-cache curl", id="heredoc"),
        pytest.param("RUN apk --no-cache add curl=8.24.0-r0", "apk --no-cache add curl=8.24.0-r0", id="options-first"),
        pytest.param("RUN apk add curl=8.24.0-r0", "apk add curl=8.24.0-r0", id="cache-kept"),
        pytest.param("RUN apk add --no-cache", "apk add --no-cache", id="no-package"),
        pytest.param("RUN apk upgrade --no-cache", "apk upgrade --no-cache", id="upgrade"),
        pytest.param(
            "RUN apk add --no-cache curl=8.24.0-r0 && apk upgrade", "apk upgrade", id="second-call-in-one-instruction"
        ),
        pytest.param(
            "RUN printf '%s\\n' curl | xargs -E RUN apk add --no-cache bash=5.3-r15",
            "RUN apk add --no-cache bash=5.3-r15",
            id="run-as-an-argument",
        ),
        pytest.param(
            "RUN echo fetch 300 packages apk add --no-cache curl=8.24.0-r0",
            "packages apk add --no-cache curl=8.24.0-r0",
            id="wrapper-that-does-not-start-a-command",
        ),
        pytest.param(
            "RUN fetch x packages apk add --no-cache curl=8.24.0-r0",
            "packages apk add --no-cache curl=8.24.0-r0",
            id="wrapper-without-a-numeric-bound",
        ),
        pytest.param(
            "RUN <<EOF\nxargs apk add --no-cache bash=5.3-r15\nEOF",
            "xargs apk add --no-cache bash=5.3-r15",
            id="arguments-from-another-command-in-a-heredoc",
        ),
        pytest.param(
            "RUN retry 300 packages apk add --no-cache curl=8.24.0-r0",
            "packages apk add --no-cache curl=8.24.0-r0",
            id="wrapper-not-named-fetch",
        ),
        pytest.param(
            "RUN apk add --no-cache curl=8.24.0-r0;true",
            "apk add --no-cache curl=8.24.0-r0;true",
            id="package-joined-to-another-command",
        ),
        pytest.param('RUN echo "apk upgrade is disabled"', 'echo "apk upgrade is disabled"', id="echoed-message"),
    ],
)
def test_other_apk_text_is_refused_with_its_text(dockerfile_text: str, refused: str) -> None:
    assert _refused(dockerfile_text) == (refused,)


@pytest.mark.parametrize(
    "dockerfile_text",
    [
        pytest.param("RUN apk add --no-cache curl=8.24.0-r0", id="pinned"),
        pytest.param(
            "# apk upgrade is not run\nRUN fetch 300 packages \\\n    apk add --no-cache \\\n"
            "        apk-tools=2.14.10-r1 \\\n        curl=8.24.0-r0 && \\\n    rm -rf /tmp/build",
            id="pinned-in-a-wrapper-then-another-command",
        ),
        pytest.param(
            'RUN fetch() { "$@"; }; fetch 300 packages apk add --no-cache curl=8.24.0-r0',
            id="pinned-after-the-retry-function",
        ),
    ],
)
def test_a_pinned_apk_add_is_accepted(dockerfile_text: str) -> None:
    assert _apk_texts(dockerfile_text)
    assert not _refused(dockerfile_text)
