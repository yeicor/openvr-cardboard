#!/usr/bin/env bash
# Build the portable OpenXR runtime in Docker and extract it into a prefix.
#
# The image is based on Ubuntu 22.04 (glibc 2.35) and bundles third-party
# shared libraries with relative RUNPATHs, so the output works across Linux
# desktops and is used unchanged by local builds, CI and the packaged AppImage.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PREFIX="${ROOT}/out/openxr"
IMAGE="openvrcardboard-openxr-builder"
JOBS="$(nproc 2>/dev/null || echo 4)"
NO_CACHE=()

usage() {
    cat <<EOF
Usage: scripts/build-openxr-docker.sh [options]

Options:
  --prefix DIR   extract the portable runtime here (default: out/openxr)
  --image NAME   Docker image tag to build (default: ${IMAGE})
  --jobs N       parallel build jobs inside the container (default: nproc)
  --no-cache     rebuild all Docker layers
  -h, --help     show this help
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --prefix)
            if [ "$#" -lt 2 ] || [ -z "$2" ]; then
                echo "error: --prefix requires a directory" >&2
                exit 2
            fi
            PREFIX="$2"
            shift 2
            ;;
        --image)
            if [ "$#" -lt 2 ] || [ -z "$2" ]; then
                echo "error: --image requires a tag" >&2
                exit 2
            fi
            IMAGE="$2"
            shift 2
            ;;
        --jobs)
            if [ "$#" -lt 2 ] || ! [[ "$2" =~ ^[1-9][0-9]*$ ]]; then
                echo "error: --jobs requires a positive integer" >&2
                exit 2
            fi
            JOBS="$2"
            shift 2
            ;;
        --no-cache)
            NO_CACHE=(--no-cache)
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

if ! command -v docker >/dev/null 2>&1; then
    echo "error: docker is required for the portable OpenXR build" >&2
    exit 1
fi
if ! docker info >/dev/null 2>&1; then
    echo "error: the Docker daemon is not running or not accessible" >&2
    exit 1
fi

PREFIX="$(realpath -m "${PREFIX}")"
PARENT="$(dirname "${PREFIX}")"
mkdir -p "${PARENT}"
STAGING="$(mktemp -d "${PARENT}/.openxr-portable.XXXXXX")"
CONTAINER=""
cleanup() {
    if [ -n "${CONTAINER}" ]; then
        docker rm -f "${CONTAINER}" >/dev/null 2>&1 || true
    fi
    if [ -n "${STAGING}" ]; then
        rm -rf "${STAGING}"
    fi
}
trap cleanup EXIT

echo "-- Building ${IMAGE} (jobs=${JOBS})"
docker build "${NO_CACHE[@]}" \
    --build-arg "JOBS=${JOBS}" \
    -f "${ROOT}/docker/openxr.Dockerfile" \
    -t "${IMAGE}" \
    "${ROOT}"

CONTAINER="ovrc-openxr-extract-$$"
docker create --name "${CONTAINER}" "${IMAGE}" >/dev/null
docker cp "${CONTAINER}:/openxr/." "${STAGING}/"

# Validate the essential pieces before replacing the previous output.
for required in \
    bin/monado-service \
    bin/openxr-example \
    lib/libopenxr_monado.so \
    lib/libmonado.so \
    lib/libovrc_xr_capture.so \
    share/openxr/1/openxr_monado.json; do
    if [ ! -e "${STAGING}/${required}" ]; then
        echo "error: portable OpenXR output is missing ${required}" >&2
        exit 1
    fi
done

monado_wrapper=""
for candidate in "${STAGING}"/lib/libmonado.so.[0-9]*; do
    [ -f "${candidate}" ] || continue
    suffix="$(basename "${candidate}")"
    suffix="${suffix#libmonado.so.}"
    case "${suffix}" in
        *.*) continue ;;
        *)
            monado_wrapper="${candidate}"
            MONADO_SOVERSION="${suffix}"
            break
            ;;
    esac
done
if [ -z "${monado_wrapper}" ]; then
    echo "error: portable OpenXR output is missing the libmonado compatibility wrapper" >&2
    exit 1
fi
for required in \
    "lib/libmonado.so.${MONADO_SOVERSION}" \
    "lib/libmonado-real.so.${MONADO_SOVERSION}"; do
    if [ ! -e "${STAGING}/${required}" ]; then
        echo "error: portable OpenXR output is missing ${required}" >&2
        exit 1
    fi
done

chmod 755 "${STAGING}"
printf 'portable OpenXR runtime\n' > "${STAGING}/.portable"
rm -rf "${PREFIX}"
mv "${STAGING}" "${PREFIX}"
STAGING=""

echo
echo "Portable OpenXR runtime ready in ${PREFIX}"
echo "  runtime manifest : ${PREFIX}/share/openxr/1/openxr_monado.json"
echo "  service          : ${PREFIX}/bin/monado-service"
echo "  example          : ${PREFIX}/bin/openxr-example"
echo "  capture shim     : ${PREFIX}/lib/libovrc_xr_capture.so"
echo "  libmonado compat : ${PREFIX}/lib/libmonado.so.${MONADO_SOVERSION}"
