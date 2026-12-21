# syntax=docker/dockerfile:1

#   llvm ─┬─ enzyme            builds the Enzyme plugin
#         └─ toolchain ─┬─ build     compiles the wheel and repairs it to a manylinux tag
#                       └─ dev ─ test  adds gfortran and R, runs the tests
#                                 └─ wheel   only the tested wheel, for `--output`
#   wheel-test, wheel-smoke    the wheel in a clean Python, with uv and pytest or with plain pip;
#                              `--build-context wheel=dist` tests an exported wheel instead
#   toolchain ─ windows-build ─ windows-wheel   cross-compiles the Windows wheel; it is tested on
#                                                Windows, in CI

# The LLVM major version of flang, clang, opt and the Enzyme plugin; CMakeLists.txt reads it from the
# environment, so this is the only place it is set for Linux.
ARG LLVM_VERSION=23
# The Python of wheel-test and wheel-smoke, one of the python-* stages.
ARG TEST_PYTHON=3.14

FROM ghcr.io/astral-sh/uv:0.13.17@sha256:8378047194bd6f361220fb1a9af9cebb3f348ae967f2c7d5997d47fc3dd64fe9 AS uv
FROM python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1 AS python-3.11
FROM python:3.14-slim-bookworm@sha256:b295aff0442bf828c71e01c8e6f4eab2076635fd84acc31099132efda6baffb7 AS python-3.14


# Debian 12, lighter than Ubuntu. The manylinux tag does not depend on it, but on the newest glibc
# symbols the libraries use (exp, log and pow from glibc 2.29).
FROM debian:bookworm-slim@sha256:e67eeead736ff7bbe258ef088bff683635c561b1fcfefad0806c1df4ab49ce0e AS llvm
ARG LLVM_VERSION
ENV DEBIAN_FRONTEND=noninteractive LLVM_VERSION=$LLVM_VERSION
ADD --chmod=644 https://apt.llvm.org/llvm-snapshot.gpg.key /etc/apt/keyrings/llvm.asc
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && echo "deb [signed-by=/etc/apt/keyrings/llvm.asc] https://apt.llvm.org/bookworm/ llvm-toolchain-bookworm-$LLVM_VERSION main" \
        > /etc/apt/sources.list.d/llvm.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        clang-$LLVM_VERSION cmake flang-$LLVM_VERSION libclang-rt-$LLVM_VERSION-dev llvm-$LLVM_VERSION ninja-build \
    && rm -rf /var/lib/apt/lists/*


# The release Homebrew builds for macOS, so that both platforms differentiate with the same Enzyme.
FROM llvm AS enzyme
ARG ENZYME_VERSION=v0.0.320
ADD --checksum=sha256:eb7f416d80963fce84af9c06118ec04d1eb69a7c758fb4b2df3c6070a09f7ba6 \
    https://github.com/EnzymeAD/Enzyme/archive/refs/tags/$ENZYME_VERSION.tar.gz /enzyme.tar.gz
RUN apt-get update \
    && apt-get install -y --no-install-recommends libzstd-dev llvm-$LLVM_VERSION-dev zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*
RUN mkdir /src && tar -xzf /enzyme.tar.gz -C /src --strip-components 1 \
    && cmake -S /src/enzyme -B /build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER=clang-$LLVM_VERSION \
        -DCMAKE_CXX_COMPILER=clang++-$LLVM_VERSION \
        -DLLVM_DIR=/usr/lib/llvm-$LLVM_VERSION/lib/cmake/llvm \
        -DENZYME_CLANG=OFF \
    && cmake --build /build --target LLVMEnzyme-$LLVM_VERSION


FROM llvm AS toolchain
COPY --from=enzyme /build/Enzyme/LLVMEnzyme-*.so /opt/enzyme/
COPY --from=uv /uv /usr/local/bin/
# Outside the workspace, so that mounting the repository does not hide it.
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PYTHON=3.14 \
    UV_LINK_MODE=copy \
    PATH=/opt/venv/bin:$PATH


FROM toolchain AS build
WORKDIR /src
COPY . .
# auditwheel checks that the libraries need nothing beyond the manylinux libraries (libc and libm)
# and tags the wheel with the oldest glibc they run on; it needs patchelf even when it changes nothing.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv build --wheel --out-dir /linux-dist \
    && uv tool run --with patchelf==0.19.3.0 auditwheel@6.8.2 repair --wheel-dir /dist /linux-dist/*.whl \
    && uv tool run auditwheel@6.8.2 show /dist/*.whl


FROM toolchain AS dev
RUN apt-get update \
    && apt-get install -y --no-install-recommends gfortran git r-base-core r-cran-mass \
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
RUN pytest -p no:cacheprovider -n auto


# Taken from `test`, so that exporting the wheel also runs the tests.
FROM scratch AS wheel
COPY --from=test /dist /


# Windows x86-64, cross-compiled: the model's IR for x86_64-w64-windows-gnu, differentiated by the same
# Enzyme and linked by the same clang and lld, against the C runtime of llvm-mingw (UCRT variant;
# Apache-2.0 with LLVM exception, the MinGW-w64 runtime under ZPL 2.1 and similar). flang's intrinsic
# modules for Windows come from conda-forge's Windows flang runtime (Apache-2.0 with LLVM exception);
# only its .mod files are used. They are built for x86_64-pc-windows-msvc, but fit windows-gnu: they
# differ by OS only (c_long). Both pins must follow LLVM_VERSION.
FROM toolchain AS windows-build
ADD --checksum=sha256:7f4e94c4c3a22644d55d161c15c3c0cb4aae2373a83af87e460bb8c0af7058be \
    https://github.com/mstorsjo/llvm-mingw/releases/download/20261215/llvm-mingw-20261215-ucrt-ubuntu-22.04-x86_64.tar.xz \
    /llvm-mingw.tar.xz
ADD --checksum=sha256:87603db1af39e75f31027a6150eab4ea62897a4d1f444918f2518d28674cddd0 \
    https://conda.anaconda.org/conda-forge/noarch/flang-rt_win-64-23.1.7-h44ce6aa_0.conda /flang-rt.conda
RUN apt-get update \
    && apt-get install -y --no-install-recommends lld-$LLVM_VERSION unzip xz-utils zstd \
    && rm -rf /var/lib/apt/lists/*
# From llvm-mingw only the x86-64 runtime and compiler-rt; its compilers are not used.
RUN mkdir /llvm-mingw && tar -xJf /llvm-mingw.tar.xz -C /llvm-mingw --strip-components 1 --wildcards \
        '*/x86_64-w64-mingw32' "*/lib/clang/$LLVM_VERSION/lib/windows" \
    && rm /llvm-mingw.tar.xz \
    && mkdir /flang-rt && cd /flang-rt && unzip -q /flang-rt.conda 'pkg-*.tar.zst' \
    && tar --zstd -xf pkg-*.tar.zst Library/lib/clang/$LLVM_VERSION/finclude && rm pkg-*.tar.zst
WORKDIR /src
COPY . .
# _PYTHON_HOST_PLATFORM gives the wheel its win_amd64 tag. As auditwheel does for the Linux wheel, the
# check after the build fails if a DLL imports anything but the Universal CRT and kernel32, which every
# Windows 10 and later has.
RUN --mount=type=cache,target=/root/.cache/uv \
    _PYTHON_HOST_PLATFORM=win-amd64 \
    CMAKE_ARGS="-DTARGET_TRIPLE=x86_64-w64-windows-gnu -DLLVM_MINGW=/llvm-mingw -DFLANG_MODULES=/flang-rt/Library/lib/clang/$LLVM_VERSION/finclude/flang/x86_64-pc-windows-msvc" \
    uv build --wheel --out-dir /dist \
    && mkdir /tmp/wheel && unzip -q /dist/*.whl -d /tmp/wheel \
    && llvm-readobj-$LLVM_VERSION --coff-imports /tmp/wheel/adbasfor/lib/*.dll | grep -E "^File:|Name:" \
    && ! llvm-readobj-$LLVM_VERSION --coff-imports /tmp/wheel/adbasfor/lib/*.dll | grep "Name:" \
        | grep -viE "Name: (api-ms-win-crt-[a-z0-9-]+|kernel32)\.dll$"


FROM scratch AS windows-wheel
COPY --from=windows-build /dist /


# The wheel resolved afresh, as a user gets it, into a Python without compilers, R or gfortran;
# the reference tests skip. Run twice: without extras, where the torch and jax tests skip, then
# with both.
FROM python-$TEST_PYTHON AS wheel-test
COPY --from=uv /uv /usr/local/bin/
COPY --from=wheel / /dist
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system "$(echo /dist/*.whl)" pytest pytest-xdist polars
WORKDIR /app
COPY pyproject.toml ./
COPY basfor basfor
COPY examples examples
COPY tests tests
RUN python -c "import importlib.util as u; assert not any(u.find_spec(m) for m in ('torch', 'jax')), 'extras installed'" \
    && pytest -p no:cacheprovider -n auto -rs
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system --torch-backend cpu "$(echo /dist/*.whl)[torch,jax]"
RUN pytest -p no:cacheprovider -n auto


# Plain pip: the torch extra from the CPU index (a later version on PyPI would also do, but is larger),
# then the jax extra.
FROM python-$TEST_PYTHON AS wheel-smoke
COPY --from=wheel / /dist
RUN pip install --no-cache-dir --root-user-action ignore \
    --extra-index-url https://download.pytorch.org/whl/cpu "$(echo /dist/*.whl)[torch]"
WORKDIR /app
COPY basfor/data basfor/data
COPY basfor/parameters basfor/parameters
COPY basfor/weather basfor/weather
RUN <<EOF python
from pathlib import Path

import torch
from adbasfor import Output, Param
from adbasfor.sites import load_site
from adbasfor.torch import run

site = load_site("CONIFEROUS-1", Path("basfor"))
params = torch.from_numpy(site.params).requires_grad_()
drivers = {name: torch.from_numpy(x) for name, x in {**site.drivers, "weather": site.drivers["weather"][:400]}.items()}
output = run(params, variant=site.variant, **drivers)
output[:, Output.GPP_gCm2d].mean().backward()
assert torch.isfinite(output).all() and torch.isfinite(params.grad).all()
assert params.grad[Param.LUEMAX] > 0, "more light use efficiency must raise GPP"
print(f"mean GPP {output[:, Output.GPP_gCm2d].mean():.3f} g/m2/d, d/dLUEMAX {params.grad[Param.LUEMAX]:.1f}")
EOF
# The jax extra on its own, as a second install; JAX computes in float32 unless told otherwise.
RUN pip install --no-cache-dir --root-user-action ignore "$(echo /dist/*.whl)[jax]"
RUN <<EOF python
from pathlib import Path

import jax
from adbasfor import Output, Param
from adbasfor.jax import run
from adbasfor.sites import load_site

jax.config.update("jax_enable_x64", True)
site = load_site("CONIFEROUS-1", Path("basfor"))
drivers = {**site.drivers, "weather": site.drivers["weather"][:400]}
mean_gpp = jax.jit(lambda params: run(params, variant=site.variant, **drivers)[:, Output.GPP_gCm2d].mean())
gradient = jax.grad(mean_gpp)(site.params)
assert gradient[Param.LUEMAX] > 0, "more light use efficiency must raise GPP"
print(f"JAX: mean GPP {mean_gpp(site.params):.3f} g/m2/d, d/dLUEMAX {gradient[Param.LUEMAX]:.1f}")
EOF
