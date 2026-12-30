# Runtime graphics environment helpers for packaged OpenXR launchers.
#
# Monado's null compositor shares Vulkan textures with the OpenXR client's
# OpenGL context. Both processes must therefore use the same GPU vendor. This
# fragment mirrors desktop/openvrcardboard/openxr_stack.py for launchers that
# run without Python (the standalone demo archive and packaged demo wrapper).
# It is embedded into those launchers by scripts/package_demo_linux.sh and
# scripts/package.py.

ovrc_vulkan_icd_dirs() {
    if [ -n "${OVRC_OPENXR_VULKAN_ICD_DIRS:-}" ]; then
        printf '%s\n' "${OVRC_OPENXR_VULKAN_ICD_DIRS}" | tr ':' '\n'
    else
        printf '%s\n' \
            /usr/share/vulkan/icd.d \
            /usr/local/share/vulkan/icd.d \
            /etc/vulkan/icd.d
    fi
}

ovrc_find_vulkan_icd() {
    _ovrc_saved_ifs="${IFS-}"
    IFS='
'
    for _ovrc_dir in $(ovrc_vulkan_icd_dirs); do
        [ -d "${_ovrc_dir}" ] || continue
        for _ovrc_entry in "${_ovrc_dir}"/*.json; do
            [ -f "${_ovrc_entry}" ] || continue
            _ovrc_name="$(basename "${_ovrc_entry}" | tr '[:upper:]' '[:lower:]')"
            for _ovrc_prefix in "$@"; do
                case "${_ovrc_name}" in
                    "${_ovrc_prefix}"*)
                        IFS="${_ovrc_saved_ifs}"
                        printf '%s\n' "${_ovrc_entry}"
                        return 0
                        ;;
                esac
            done
        done
    done
    IFS="${_ovrc_saved_ifs}"
    return 0
}

ovrc_gl_vendor() {
    command -v glxinfo >/dev/null 2>&1 || return 0
    if command -v timeout >/dev/null 2>&1; then
        _ovrc_glx="$(timeout 3 glxinfo -B 2>/dev/null || true)"
    else
        _ovrc_glx="$(glxinfo -B 2>/dev/null || true)"
    fi
    printf '%s\n' "${_ovrc_glx}" | awk -F: '
        {
            key = tolower($1)
            gsub(/^[[:space:]]+|[[:space:]]+$/, "", key)
            if (key == "vendor") {
                value = tolower($2)
                gsub(/^[[:space:]]+|[[:space:]]+$/, "", value)
                print value
                exit
            }
        }'
}

ovrc_choose_vulkan_icd() {
    _ovrc_vendor="$(ovrc_gl_vendor)"
    case "${_ovrc_vendor}" in
        *nvidia*) ovrc_find_vulkan_icd nvidia_icd ;;
        *amd*|*ati*|*radeon*) ovrc_find_vulkan_icd radeon_icd ;;
        *intel*) ovrc_find_vulkan_icd intel_icd ;;
        *) ovrc_find_vulkan_icd lvp_icd swrast ;;
    esac
}

ovrc_nvidia_gpu_present() {
    _ovrc_saved_ifs="${IFS-}"
    if [ -n "${OVRC_OPENXR_NVIDIA_MARKERS:-}" ]; then
        _ovrc_markers="${OVRC_OPENXR_NVIDIA_MARKERS}"
    else
        _ovrc_markers="/proc/driver/nvidia/version:/sys/module/nvidia:/dev/nvidiactl"
    fi
    IFS=:
    for _ovrc_marker in ${_ovrc_markers}; do
        if [ -e "${_ovrc_marker}" ]; then
            IFS="${_ovrc_saved_ifs}"
            return 0
        fi
    done
    IFS="${_ovrc_saved_ifs}"
    return 1
}

ovrc_apply_openxr_vulkan_environment() {
    _ovrc_existing="${VK_DRIVER_FILES:-}"
    if [ -n "${_ovrc_existing}" ]; then
        _ovrc_selected="${_ovrc_existing}"
    else
        _ovrc_selected="$(ovrc_choose_vulkan_icd)"
        if [ -z "${_ovrc_selected}" ]; then
            return 0
        fi
        VK_DRIVER_FILES="${_ovrc_selected}"
        export VK_DRIVER_FILES
    fi

    _ovrc_name="$(basename "${_ovrc_selected}" | tr '[:upper:]' '[:lower:]')"
    case "${_ovrc_name}" in
        nvidia_icd*) ;;
        *)
            if [ -z "${_ovrc_existing}" ] && ovrc_nvidia_gpu_present; then
                _ovrc_nvidia="$(ovrc_find_vulkan_icd nvidia_icd)"
                if [ -n "${_ovrc_nvidia}" ]; then
                    _ovrc_selected="${_ovrc_nvidia}"
                    VK_DRIVER_FILES="${_ovrc_selected}"
                    export VK_DRIVER_FILES
                    _ovrc_name="$(basename "${_ovrc_selected}" | tr '[:upper:]' '[:lower:]')"
                fi
            fi
            ;;
    esac

    case "${_ovrc_name}" in
        nvidia_icd*)
            _ovrc_use_nvidia=0
            if ovrc_nvidia_gpu_present; then
                _ovrc_use_nvidia=1
            else
                case "$(ovrc_gl_vendor)" in
                    *nvidia*) _ovrc_use_nvidia=1 ;;
                esac
            fi
            if [ "${_ovrc_use_nvidia}" = 1 ]; then
                if [ -z "${__NV_PRIME_RENDER_OFFLOAD+x}" ]; then
                    __NV_PRIME_RENDER_OFFLOAD=1
                fi
                export __NV_PRIME_RENDER_OFFLOAD
                __GLX_VENDOR_LIBRARY_NAME=nvidia
                export __GLX_VENDOR_LIBRARY_NAME
            fi
            ;;
    esac
}
