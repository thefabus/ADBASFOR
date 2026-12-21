# Run these inside the dev container, except the docker-* ones and ci.

# Compile the library into adbasfor/lib; only reruns the steps that changed
build:
    cmake -S . -B build/cmake -G Ninja
    cmake --build build/cmake
    cmake --install build/cmake --prefix .

# Run the tests against the working tree
test: build
    pytest

# Build the wheel into dist/
wheel:
    uv build --wheel

# Build the wheel in a clean container and run all tests against it
docker-test:
    docker build --target test .

# Export the tested wheel into dist/, as CI does
docker-wheel:
    rm -rf dist
    docker build --target wheel --output dist .

# Cross-compile the Windows x86-64 wheel into dist/; CI tests it on Windows
docker-windows-wheel:
    docker build --target windows-wheel --output dist .

# Install the wheel in dist/ into clean Python images: the tests with uv, then a short run with pip
docker-wheel-test *pythons="3.11 3.14":
    #!/usr/bin/env bash
    set -euo pipefail
    for python in {{pythons}}; do
        docker build --target wheel-test --build-arg TEST_PYTHON=$python --build-context wheel=dist .
    done
    docker build --target wheel-smoke --build-context wheel=dist .

# Reproduce docs/benchmark.png and the numbers in docs/benchmark.md (about 20 minutes)
benchmark: build
    examples/benchmark.sh

# The same from the host, in the tested image
docker-benchmark:
    docker build --target test -t adbasfor-test .
    docker run --rm -v "$PWD:/workspace" -w /workspace adbasfor-test examples/benchmark.sh

# Run the Linux x86-64 jobs of the GitHub Actions workflow locally with act (https://github.com/nektos/act), on the host
ci:
    act -P ubuntu-latest=catthehacker/ubuntu:act-latest --matrix runner:ubuntu-latest --artifact-server-path /tmp/act-artifacts
