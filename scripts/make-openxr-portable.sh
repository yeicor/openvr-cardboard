#!/usr/bin/env bash
# Make an OpenXR runtime prefix portable across Linux distributions.
#
# Third-party shared libraries the binaries or libraries need are copied into
# <prefix>/lib, and relative RUNPATHs are written so the tree works from any
# location without LD_LIBRARY_PATH:
#
#   binaries: $ORIGIN/../lib
#   libraries: $ORIGIN
#
# glibc, the compiler runtime (libstdc++, libgcc_s) and the graphics driver
# stack (Vulkan loader, libglvnd/GL, DRM/GBM) must always come from the host:
# GPU vendors and Vulkan ICD manifests are built against the host copies, and
# shadowing them with an older bundled library breaks drivers at runtime.

set -euo pipefail

PREFIX="${1:-}"
if [ -z "${PREFIX}" ] || [ "$#" -ne 1 ]; then
    echo "usage: scripts/make-openxr-portable.sh PREFIX" >&2
    exit 2
fi

if ! command -v patchelf >/dev/null 2>&1; then
    echo "error: patchelf is required to make the runtime portable" >&2
    exit 1
fi
if ! command -v ldd >/dev/null 2>&1; then
    echo "error: ldd is required to make the runtime portable" >&2
    exit 1
fi

PREFIX="$(cd "${PREFIX}" && pwd)"
LIB="${PREFIX}/lib"
mkdir -p "${PREFIX}/bin" "${LIB}"

is_system_library() {
    case "$1" in
        # glibc and the dynamic loader
        libc.so.*|libm.so.*|libdl.so.*|libpthread.so.*|librt.so.*|\
        libresolv.so.*|libutil.so.*|libnsl.so.*|libanl.so.*|\
        libthread_db.so.*|ld-linux-*.so.*|linux-vdso.so.*)
            return 0
            ;;
        # C/C++ compiler runtime (coupled to host libraries and GPU drivers)
        libstdc++.so.*|libgcc_s.so.*)
            return 0
            ;;
        # Graphics driver stack and Vulkan loader/ICD interfaces
        libvulkan.so.*|libGL.so.*|libGLX.so.*|libEGL.so.*|libGLES*.so.*|\
        libOpenGL.so.*|libGLdispatch.so.*|libGLU.so.*|libdrm.so.*|libgbm.so.*)
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

# Remove any host-provided libraries accidentally left in the prefix by an
# earlier run; they must never shadow the machine's own runtime or GPU stack.
for existing in "${LIB}"/*; do
    [ -e "${existing}" ] || continue
    name="$(basename "${existing}")"
    if is_system_library "${name}"; then
        rm -f "${existing}"
    fi
done

mapfile -t ELF_FILES < <(
    find "${PREFIX}/bin" "${LIB}" -type f \
        \( -name '*.so' -o -name '*.so.*' -o -perm -u+x \) |
        sort
)
if [ "${#ELF_FILES[@]}" -eq 0 ]; then
    echo "error: no binaries or shared libraries found under ${PREFIX}" >&2
    exit 1
fi

# Collect the transitive shared-library closure reported by ldd for every
# binary and library.  ldd resolves using the build container's libraries,
# which match the baseline glibc/SONAMEs used for compilation.
declare -A COPIED=()
while IFS= read -r line; do
    path=""
    case "${line}" in
        *"=> /"*)
            path="${line#*=> }"
            path="${path%% *}"
            ;;
        /*)
            path="${line%% *}"
            ;;
    esac
    [ -n "${path}" ] || continue
    [ -f "${path}" ] || continue
    # Prefer the real file behind a symlink so the destination is a regular
    # file (package.py dereferences symlinks too).
    real="$(readlink -f "${path}")"
    name="$(basename "${path}")"
    if is_system_library "${name}"; then
        continue
    fi
    # Already part of the prefix (including the symlinked SONAMEs built by
    # CMake) — never copy onto ourselves.
    case "${real}" in
        "${PREFIX}"/*)
            continue
            ;;
    esac
    destination="${LIB}/${name}"
    if [ -e "${destination}" ]; then
        continue
    fi
    cp -L --preserve=mode,timestamps "${real}" "${destination}"
    COPIED["${name}"]=1
done < <(
    for elf in "${ELF_FILES[@]}"; do
        ldd "${elf}" 2>/dev/null || true
    done | sort -u
)

# Patch every real ELF file (skip symlinks to patch each inode once).
while IFS= read -r elf; do
    [ -L "${elf}" ] && continue
    if ! readelf -h "${elf}" >/dev/null 2>&1; then
        continue
    fi
    case "${elf}" in
        "${PREFIX}"/bin/*)
            rpath='$ORIGIN/../lib'
            ;;
        *)
            rpath='$ORIGIN'
            ;;
    esac
    # Use DT_RUNPATH, not DT_RPATH: the loader applies it only to the
    # object's own direct dependencies, so host drivers and Vulkan ICDs
    # dlopened later never resolve against bundled libraries.
    patchelf --remove-rpath "${elf}" 2>/dev/null || true
    patchelf --set-rpath "${rpath}" "${elf}"
done < <(
    find "${PREFIX}/bin" "${LIB}" -type f | sort
)

echo "Portable OpenXR runtime ready in ${PREFIX}"
echo "  bundled shared libraries: $(find "${LIB}" -maxdepth 1 -type f -name '*.so*' | wc -l)"
