#!/usr/bin/env bash
# In-container builder for the real OpenXR stack:
#
#   * Monado with the remote driver and the null compositor
#   * the Khronos OpenXR loader (a recent loader is needed by the example)
#   * Monado's openxr-simple-example application
#   * the OpenVR Cardboard OpenXR capture shim
#
# Normal builds and CI use scripts/build-openxr-docker.sh, which runs this
# script inside docker/openxr.Dockerfile, makes the result portable with
# scripts/make-openxr-portable.sh and extracts a ready-to-use tree.  This
# script is only the in-container CMake build step and assumes all build
# dependencies below are already installed; it is not a user-facing OpenXR
# setup path.  Sources are cloned into <prefix>/src.
#
# Build dependencies on Debian/Ubuntu:
#   ca-certificates build-essential cmake ninja-build pkg-config git \
#   libeigen3-dev libvulkan-dev vulkan-tools glslang-tools \
#   libgl1-mesa-dev libglu1-mesa-dev libx11-dev libx11-xcb-dev \
#   libxrandr-dev libxinerama-dev \
#   libxcb1-dev libxcb-randr0-dev libxcb-xfixes0-dev \
#   libxcb-xinerama0-dev libxcb-present-dev libxcb-sync-dev \
#   libxcb-dri3-dev libxcb-glx0-dev libudev-dev libusb-1.0-0-dev \
#   zlib1g-dev libbsd-dev libsdl2-dev libjpeg-dev libpng-dev
#
# At run time the example uses the host SDL2/OpenGL/Vulkan stack (or the
# bundled copy) and Xvfb or a desktop display.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PREFIX="${OVRC_OPENXR_ROOT:-${ROOT}/out/openxr}"
JOBS="${OVRC_BUILD_JOBS:-$(nproc 2>/dev/null || echo 4)}"
FORCE=0

MONADO_URL="https://gitlab.freedesktop.org/monado/monado.git"
MONADO_REV="bd5168b59587c328f5ad8112543f8bd28192f731"
OPENXR_SDK_URL="https://github.com/KhronosGroup/OpenXR-SDK.git"
OPENXR_SDK_REV="955db1688a7e783c24a3a6bf48f9ebef203715b9"
EXAMPLE_URL="https://gitlab.freedesktop.org/monado/demos/openxr-simple-example.git"
EXAMPLE_REV="bf920800ff156424e2710e3ca63f84be121e62cb"

usage() {
    cat <<EOF
Usage: scripts/build-openxr.sh [options]

Options:
  --prefix DIR   install prefix (default: out/openxr)
  --jobs N       parallel build jobs (default: nproc)
  --force        rebuild even when the outputs already exist
  -h, --help     show this help
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --prefix)
            if [ "$#" -lt 2 ] || [ -z "$2" ]; then
                echo "error: --prefix requires a directory" >&2
                usage >&2
                exit 2
            fi
            PREFIX="$2"
            shift 2
            ;;
        --jobs)
            if [ "$#" -lt 2 ] || ! [[ "$2" =~ ^[1-9][0-9]*$ ]]; then
                echo "error: --jobs requires a positive integer" >&2
                usage >&2
                exit 2
            fi
            JOBS="$2"
            shift 2
            ;;
        --force)
            FORCE=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown argument $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if ! [[ "${JOBS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "error: OVRC_BUILD_JOBS must be a positive integer" >&2
    exit 2
fi

PREFIX="$(mkdir -p "${PREFIX}" && cd "${PREFIX}" && pwd)"
SRC="${PREFIX}/src"
mkdir -p "${SRC}" "${PREFIX}/include" "${PREFIX}/lib" "${PREFIX}/bin"

need() {
    for tool in "$@"; do
        if ! command -v "${tool}" >/dev/null 2>&1; then
            echo "error: required build tool not found: ${tool}" >&2
            exit 1
        fi
    done
}

need git cmake ninja cc pkg-config patchelf

clone_at() {
    local url="$1" revision="$2" target="$3"
    if [ -d "${target}/.git" ]; then
        if [ "$(git -C "${target}" rev-parse HEAD)" = "${revision}" ]; then
            return
        fi
        git -C "${target}" fetch --depth 1 origin "${revision}"
    else
        rm -rf "${target}"
        git clone --filter=blob:none --no-checkout "${url}" "${target}"
        git -C "${target}" fetch --depth 1 origin "${revision}"
    fi
    git -C "${target}" checkout --detach "${revision}"
}

install_doc() {
    local source="$1" name="$2"
    [ -f "${source}/LICENSE" ] || return 0
    mkdir -p "${PREFIX}/share/doc/${name}"
    install -m 644 "${source}/LICENSE" "${PREFIX}/share/doc/${name}/LICENSE"
}

install_example_docs() {
    local source="$1"
    install_doc "${source}" openxr-simple-example
    if [ -f "${source}/Readme.md" ]; then
        mkdir -p "${PREFIX}/share/doc/openxr-simple-example"
        install -m 644 "${source}/Readme.md" \
            "${PREFIX}/share/doc/openxr-simple-example/Readme.md"
    fi
}

build_monado() {
    local source="${SRC}/monado"
    local build="${PREFIX}/build/monado"
    local stamp="${PREFIX}/lib/libopenxr_monado.so"
    if [ "${FORCE}" -eq 0 ] && [ -f "${stamp}" ] && [ -x "${PREFIX}/bin/monado-service" ]; then
        echo "-- Monado already built"
        install_doc "${source}" monado
        return
    fi
    echo "-- Building Monado"
    clone_at "${MONADO_URL}" "${MONADO_REV}" "${source}"
    rm -rf "${build}"
    cmake -S "${source}" -B "${build}" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="${PREFIX}" \
        -DXRT_MODULE_COMPOSITOR_MAIN=OFF \
        -DXRT_MODULE_COMPOSITOR_NULL=ON \
        -DXRT_BUILD_DRIVER_REMOTE=ON \
        -DXRT_BUILD_DRIVER_SIMULATED=ON \
        -DXRT_FEATURE_SERVICE=ON \
        -DXRT_FEATURE_DEBUG_GUI=OFF \
        -DXRT_FEATURE_WINDOW_PEEK=OFF \
        -DXRT_FEATURE_OPENVR=OFF \
        -DXRT_FEATURE_STEAMVR_PLUGIN=OFF \
        -DXRT_BUILD_SAMPLES=OFF \
        -DXRT_MODULE_AUX_VIVE=ON \
        -DXRT_MODULE_AUX_HTC=ON \
        -DXRT_FEATURE_SLAM=OFF \
        -DXRT_FEATURE_IPC_CLIENT=OFF
    cmake --build "${build}" --parallel "${JOBS}"
    cmake --install "${build}"
    install_doc "${source}" monado
}

build_loader() {
    local source="${SRC}/OpenXR-SDK"
    local build="${PREFIX}/build/openxr-sdk"
    local stamp="${PREFIX}/lib/libopenxr_loader.so"
    if [ "${FORCE}" -eq 0 ] && [ -e "${stamp}" ]; then
        echo "-- OpenXR loader already built"
        return
    fi
    echo "-- Building the Khronos OpenXR loader"
    clone_at "${OPENXR_SDK_URL}" "${OPENXR_SDK_REV}" "${source}"
    rm -rf "${build}"
    cmake -S "${source}" -B "${build}" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="${PREFIX}" \
        -DBUILD_TESTS=OFF \
        -DBUILD_API_LAYERS=OFF \
        -DBUILD_LOADER=ON
    cmake --build "${build}" --parallel "${JOBS}"
    cmake --install "${build}"
}

build_example() {
    local source="${SRC}/openxr-simple-example"
    local build="${PREFIX}/build/openxr-example"
    local stamp="${PREFIX}/bin/openxr-example"
    if [ "${FORCE}" -eq 0 ] && [ -x "${stamp}" ]; then
        echo "-- openxr-simple-example already built"
        install_example_docs "${source}"
        return
    fi
    echo "-- Building openxr-simple-example"
    clone_at "${EXAMPLE_URL}" "${EXAMPLE_REV}" "${source}"
    rm -rf "${build}"
    cmake -S "${source}" -B "${build}" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_PREFIX_PATH="${PREFIX}" \
        -DCMAKE_INSTALL_PREFIX="${PREFIX}"
    cmake --build "${build}" --parallel "${JOBS}"
    install -m 755 "${build}/openxr-example" "${stamp}"
    # The example is redistributed in Linux packages, so ship its BSL-1.0
    # license with the installed runtime tree. The Windows demo script copies
    # the same files next to the executable.
    install_example_docs "${source}"
}

build_shim() {
    local source="${ROOT}/shim/openxr_capture_shim.c"
    local target="${PREFIX}/lib/libovrc_xr_capture.so"
    if [ "${FORCE}" -eq 0 ] && [ -f "${target}" ] &&
        [ "${target}" -nt "${source}" ]; then
        echo "-- capture shim already built"
        return
    fi
    echo "-- Building the OpenXR capture shim"
    mkdir -p "${PREFIX}/include"
    if [ ! -f "${PREFIX}/include/openxr/openxr.h" ]; then
        echo "error: OpenXR headers are missing from ${PREFIX}/include" >&2
        exit 1
    fi
    # Bind our exported hook and proc-address symbols inside the shim even
    # when it is loaded as the active OpenXR runtime while an application has
    # already loaded libopenxr_loader. Otherwise the loader's trampolines
    # preempt the shim's own xrGetInstanceProcAddr and hook pointers, which
    # deadlocks the loader on its recursive initialization mutex.
    cc -shared -fPIC -O2 -Wall -Wextra \
        -I"${PREFIX}/include" \
        -Wl,-Bsymbolic-functions \
        -o "${target}" "${source}" \
        -ljpeg -ldl -lpthread -lm
}

build_monado_compat() {
    local source="${ROOT}/shim/monado_reference_space_compat.c"
    local libdir="${PREFIX}/lib"

    # Discover the libmonado SONAME installed by the pinned Monado revision.
    # Keep the unmodified libmonado under a distinct SONAME so the wrapper can
    # depend on it without colliding with its own public filename. The wrapper
    # takes over the public SONAME because that is what the runtime manifest's
    # MND_libmonado_path points to.
    local original=""
    for candidate in "${libdir}"/libmonado.so.[0-9]*.[0-9]*; do
        if [ -f "${candidate}" ] && [ ! -L "${candidate}" ]; then
            original="${candidate}"
            break
        fi
    done

    local monado_version=""
    if [ -n "${original}" ]; then
        monado_version="$(basename "${original}")"
        monado_version="${monado_version#libmonado.so.}"
    else
        for candidate in "${libdir}"/libmonado-real.so.[0-9]*.[0-9]*; do
            if [ -f "${candidate}" ] && [ ! -L "${candidate}" ]; then
                monado_version="$(basename "${candidate}")"
                monado_version="${monado_version#libmonado-real.so.}"
                break
            fi
        done
    fi
    if [ -z "${monado_version}" ]; then
        echo "error: libmonado library was not installed under ${libdir}" >&2
        exit 1
    fi
    local soversion="${monado_version%%.*}"
    if ! [[ "${soversion}" =~ ^[0-9]+$ ]]; then
        echo "error: could not determine libmonado SONAME from ${monado_version}" >&2
        exit 1
    fi
    MONADO_SOVERSION="${soversion}"
    local wrapper="${libdir}/libmonado.so.${soversion}"
    local real="${libdir}/libmonado-real.so.${monado_version}"
    local real_link="${libdir}/libmonado-real.so.${soversion}"

    if [ -n "${original}" ] && [ -f "${original}" ]; then
        if [ ! -f "${real}" ] || [ "${original}" -nt "${real}" ]; then
            cp -L --preserve=mode,timestamps "${original}" "${real}"
        fi
    fi
    if [ ! -f "${real}" ]; then
        echo "error: real libmonado library was not installed under ${libdir}" >&2
        exit 1
    fi
    patchelf --set-soname "libmonado-real.so.${soversion}" "${real}"
    ln -sfn "$(basename "${real}")" "${real_link}"

    echo "-- Building the Monado compatibility wrapper"
    local temporary="${wrapper}.new"
    rm -f "${temporary}"
    # The wrapper resolves the real library through dlsym(RTLD_NEXT), so it
    # has no direct symbol references to keep DT_NEEDED without --no-as-needed.
    cc -shared -fPIC -O2 -Wall -Wextra \
        -I"${PREFIX}/include" \
        -Wl,-soname,libovrc_monado_compat.so \
        -Wl,-rpath,'$ORIGIN' \
        -o "${temporary}" "${source}" \
        -L"${libdir}" -Wl,--no-as-needed \
        -l:"libmonado-real.so.${soversion}" -Wl,--as-needed \
        -ldl -lpthread
    rm -f "${wrapper}"
    mv "${temporary}" "${wrapper}"
    ln -sfn "libmonado.so.${soversion}" "${libdir}/libmonado.so"
}

build_monado
build_loader
build_example
build_shim
build_monado_compat

cat <<EOF

OpenXR runtime ready in ${PREFIX}

  runtime manifest : ${PREFIX}/share/openxr/1/openxr_monado.json
  service          : ${PREFIX}/bin/monado-service
  example          : ${PREFIX}/bin/openxr-example
  capture shim     : ${PREFIX}/lib/libovrc_xr_capture.so
  libmonado compat : ${PREFIX}/lib/libmonado.so.${MONADO_SOVERSION}

Run the recorded emulator E2E with:

  OVRC_OPENXR_ROOT=${PREFIX} scripts/run-e2e.sh emulator
EOF
