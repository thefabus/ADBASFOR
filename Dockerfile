# syntax=docker/dockerfile:1

#   llvm ─┬─ enzyme            builds the Enzyme plugin
#         └─ toolchain ─┬─ build     compiles the wheel
#                       └─ dev ─ test  adds gfortran and R, runs the tests
#                                 └─ wheel   only the tested wheel, for `--output`

FROM ghcr.io/astral-sh/uv:0.13.17@sha256:8378047194bd6f361220fb1a9af9cebb3f348ae967f2c7d5997d47fc3dd64fe9 AS uv


FROM ubuntu:22.04@sha256:f8094bc50f643efc04935a4bc01e4050c7e117cfaefc6653c8215aa876f7762f AS llvm
ARG LLVM_VERSION=16
ENV DEBIAN_FRONTEND=noninteractive
ADD --chmod=644 https://apt.llvm.org/llvm-snapshot.gpg.key /etc/apt/keyrings/llvm.asc
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && echo "deb [signed-by=/etc/apt/keyrings/llvm.asc] https://apt.llvm.org/jammy/ llvm-toolchain-jammy-$LLVM_VERSION main" \
        > /etc/apt/sources.list.d/llvm.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        clang-$LLVM_VERSION cmake flang-$LLVM_VERSION llvm-$LLVM_VERSION ninja-build \
    && rm -rf /var/lib/apt/lists/*


FROM llvm AS enzyme
ARG ENZYME_VERSION=v0.0.318
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        g++ git libzstd-dev llvm-$LLVM_VERSION-dev zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 --branch $ENZYME_VERSION https://github.com/EnzymeAD/Enzyme /src \
    && cmake -S /src/enzyme -B /build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DLLVM_DIR=/usr/lib/llvm-$LLVM_VERSION/lib/cmake/llvm \
        -DENZYME_CLANG=OFF \
    && cmake --build /build --target LLVMEnzyme-$LLVM_VERSION


FROM llvm AS toolchain
COPY --from=enzyme /build/Enzyme/LLVMEnzyme-$LLVM_VERSION.so /opt/enzyme/
COPY --from=uv /uv /usr/local/bin/
# Outside the workspace, so that mounting the repository does not hide it.
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PYTHON=3.12 \
    UV_LINK_MODE=copy \
    PATH=/opt/venv/bin:$PATH


FROM toolchain AS build
WORKDIR /src
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv uv build --wheel --out-dir /dist


FROM toolchain AS dev
RUN apt-get update \
    && apt-get install -y --no-install-recommends gfortran git r-base-core \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-install-project


FROM dev AS test
COPY --from=build /dist /dist
RUN uv pip install --python /opt/venv --no-deps /dist/*.whl
# Without adbasfor/, so that the tests import the installed wheel.
COPY basfor basfor
COPY native native
COPY examples examples
COPY tests tests
RUN pytest -p no:cacheprovider


# Taken from `test`, so that exporting the wheel also runs the tests.
FROM scratch AS wheel
COPY --from=test /dist /
