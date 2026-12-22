#!/usr/bin/env bash
set -euo pipefail

sdist=$(realpath "$1")
output=$(realpath "$2")
mkdir -p "$output"
work=$(mktemp -d)
cd "$work"

printf '%s  %s\n' "$3" "$sdist" | sha256sum --check --strict

/opt/python/cp313-cp313/bin/python -m venv venv
cat > build-requirements.txt <<'REQUIREMENTS'
numpy==2.2.6 --hash=sha256:1bc23a79bfabc5d056d106f9befb8d50c31ced2fbc70eedb8155aec74a45798f
setuptools==68.1.2 --hash=sha256:3d8083eed2d13afc9426f227b24fd1659489ec107c0e86cec2ffdde5c92e790b
wheel==0.45.1 --hash=sha256:708e7481cc80179af0e556bbf0cc00b8444c7321e2700b8d8580231d13017248
REQUIREMENTS

venv/bin/python -m pip --disable-pip-version-check install --no-deps --only-binary=:all: \
  --require-hashes -r build-requirements.txt
# Debug paths from pip's temporary source directory would change the ELF build ID.
SOURCE_DATE_EPOCH=1726254431 CFLAGS=-g0 CXXFLAGS=-g0 venv/bin/python -m pip --disable-pip-version-check wheel \
  --no-deps --no-build-isolation --wheel-dir raw "$sdist"
SOURCE_DATE_EPOCH=1726254431 auditwheel repair --strip --plat manylinux2014_x86_64 --wheel-dir "$output" raw/*.whl
wheel="$output/ml_dtypes-0.4.1-cp313-cp313-manylinux2014_x86_64.manylinux_2_17_x86_64.whl"
venv/bin/python -m pip --disable-pip-version-check install --no-deps "$wheel"
venv/bin/python -c 'from ml_dtypes import bfloat16; import numpy as np; assert np.ones(2, dtype=bfloat16).sum() == 2'
sha256sum "$wheel"
