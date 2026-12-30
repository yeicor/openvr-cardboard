#!/usr/bin/env bash
# Package the built portable OpenXR runtime as a standalone Linux demo archive.
#
# The archive contains Monado's openxr-simple-example, the portable Monado
# runtime and OpenXR loader, the capture shim, and a small launcher that points
# the OpenXR loader at the bundled runtime manifest.

set -euo pipefail
umask 022

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PREFIX="${REPO_ROOT}/out/openxr"
OUTPUT="${REPO_ROOT}/out/openxr-simple-example-linux-x64.tar.gz"

usage() {
    cat <<EOF
Usage: scripts/package_demo_linux.sh [options]

Options:
  --root DIR      portable OpenXR runtime prefix (default: out/openxr)
  --output FILE   output tar.gz path
                  (default: out/openxr-simple-example-linux-x64.tar.gz)
  -h, --help      show this help
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --root)
            if [ "$#" -lt 2 ] || [ -z "$2" ]; then
                echo "error: --root requires a directory" >&2
                usage >&2
                exit 2
            fi
            PREFIX="$2"
            shift 2
            ;;
        --output)
            if [ "$#" -lt 2 ] || [ -z "$2" ]; then
                echo "error: --output requires a file" >&2
                usage >&2
                exit 2
            fi
            OUTPUT="$2"
            shift 2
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

if [ ! -d "${PREFIX}" ]; then
    echo "error: OpenXR runtime prefix does not exist: ${PREFIX}" >&2
    exit 1
fi
PREFIX="$(cd "${PREFIX}" && pwd)"

for required in \
    bin/openxr-example \
    bin/monado-service \
    lib/libopenxr_loader.so.1 \
    lib/libopenxr_monado.so \
    lib/libmonado.so \
    share/openxr/1/openxr_monado.json; do
    if [ ! -e "${PREFIX}/${required}" ]; then
        echo "error: portable OpenXR runtime is missing ${required}" >&2
        exit 1
    fi
done
if [ ! -x "${PREFIX}/bin/openxr-example" ] || [ ! -x "${PREFIX}/bin/monado-service" ]; then
    echo "error: OpenXR demo binaries are not executable" >&2
    exit 1
fi

OUTPUT_DIR="$(dirname "${OUTPUT}")"
mkdir -p "${OUTPUT_DIR}"
OUTPUT="$(cd "${OUTPUT_DIR}" && pwd)/$(basename "${OUTPUT}")"

STAGING="$(mktemp -d "${TMPDIR:-/tmp}/ovrc-demo-linux.XXXXXX")"
trap 'rm -rf "${STAGING}"' EXIT
DEMO_ROOT="${STAGING}/openxr-simple-example"
mkdir -p "${DEMO_ROOT}/bin"

install -m 755 "${PREFIX}/bin/openxr-example" "${DEMO_ROOT}/bin/openxr-example"
install -m 755 "${PREFIX}/bin/monado-service" "${DEMO_ROOT}/bin/monado-service"
cp -a "${PREFIX}/lib" "${DEMO_ROOT}/lib"
cp -a "${PREFIX}/share" "${DEMO_ROOT}/share"

for document in LICENSE Readme.md; do
    source="${PREFIX}/share/doc/openxr-simple-example/${document}"
    if [ -f "${source}" ]; then
        install -m 644 "${source}" "${DEMO_ROOT}/${document}"
    fi
done

cat > "${DEMO_ROOT}/openxr-example" <<'EOF'
#!/bin/sh
# Run the bundled openxr-simple-example on the bundled portable OpenXR runtime.
HERE="$(dirname "$(readlink -f "$0")")"
DEMO="$HERE/bin/openxr-example"
if [ ! -x "$DEMO" ]; then
    echo "error: the bundled openxr-example binary is missing" >&2
    exit 2
fi
: "${XR_RUNTIME_JSON:=$HERE/share/openxr/1/openxr_monado.json}"
export XR_RUNTIME_JSON
EOF
cat "${REPO_ROOT}/scripts/openxr-runtime-env.sh" >> "${DEMO_ROOT}/openxr-example"
cat >> "${DEMO_ROOT}/openxr-example" <<'EOF'
ovrc_apply_openxr_vulkan_environment
SHIM="$HERE/lib/libovrc_xr_capture.so"
if [ -f "$SHIM" ]; then
    export LD_PRELOAD="$SHIM${LD_PRELOAD:+:$LD_PRELOAD}"
fi
: "${OVRC_CAPTURE_HOST:=127.0.0.1}"
: "${OVRC_CAPTURE_PORT:=39102}"
: "${OVRC_CAPTURE_FPS:=120}"
: "${OVRC_CAPTURE_QUALITY:=65}"
: "${OVRC_CAPTURE_EYE_WIDTH:=1200}"
: "${OVRC_CAPTURE_EYE_HEIGHT:=1080}"
export OVRC_CAPTURE_HOST OVRC_CAPTURE_PORT OVRC_CAPTURE_FPS
export OVRC_CAPTURE_QUALITY OVRC_CAPTURE_EYE_WIDTH OVRC_CAPTURE_EYE_HEIGHT
exec "$DEMO" "$@"
EOF
chmod 755 "${DEMO_ROOT}/openxr-example"

cat > "${DEMO_ROOT}/README.txt" <<'EOF'
OpenVR Cardboard standalone OpenXR demo (Linux x86_64)

This archive contains Monado's openxr-simple-example together with the
portable Monado runtime, the Khronos OpenXR loader and the OpenVR Cardboard
capture shim.

Start OpenVR Cardboard and tracking first so Monado's remote driver is
reachable, then run:

    ./openxr-example

The launcher points XR_RUNTIME_JSON at the bundled runtime manifest unless you
already set it, selects a Vulkan driver matching the OpenGL client (including
NVIDIA PRIME offload on hybrid laptops), and preloads the capture shim when it
is present. The demo is also bundled in the Linux portable package
(openvrcardboard-demo) and AppImage (demo); this archive is for running it
standalone.
EOF
chmod 644 "${DEMO_ROOT}/README.txt"
chmod -R a+rX "${DEMO_ROOT}"

tar -C "${STAGING}" -czf "${OUTPUT}" openxr-simple-example
echo "Demo: ${OUTPUT}"
