# Run these inside the dev container, except the docker-* ones.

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
    docker build --target wheel --output dist .
