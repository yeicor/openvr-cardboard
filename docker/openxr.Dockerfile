# Reproducible portable OpenXR runtime build.
#
# Builds Monado, the Khronos OpenXR loader, openxr-simple-example and the
# OpenVR Cardboard capture shim on a glibc 2.35 baseline (Ubuntu 22.04), then
# bundles third-party shared libraries next to them and sets relative RUNPATHs.
# glibc, the C/C++ runtime and GPU driver libraries stay host-provided so the
# resulting tree works on most Linux desktops without a build environment or
# distro-specific SONAME packages.
#
# Build through scripts/build-openxr-docker.sh, which extracts the scratch
# output stage into out/openxr (or a requested prefix).

FROM ubuntu:26.04@sha256:a8417def3fc37c2d8cf513fe69ef871d415a45a27847779fae461c5047710edd AS builder

ARG JOBS=4

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        build-essential \
        cmake \
        ninja-build \
        pkg-config \
        git \
        patchelf \
        file \
        binutils \
        libeigen3-dev \
        libvulkan-dev \
        vulkan-tools \
        glslang-tools \
        libgl1-mesa-dev \
        libglu1-mesa-dev \
        libx11-dev \
        libx11-xcb-dev \
        libxrandr-dev \
        libxinerama-dev \
        libxcb1-dev \
        libxcb-randr0-dev \
        libxcb-xfixes0-dev \
        libxcb-xinerama0-dev \
        libxcb-present-dev \
        libxcb-sync-dev \
        libxcb-dri3-dev \
        libxcb-glx0-dev \
        libudev-dev \
        libusb-1.0-0-dev \
        libdbus-1-dev \
        zlib1g-dev \
        libbsd-dev \
        libsdl2-dev \
        libjpeg-dev \
        libpng-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /source

COPY scripts/build-openxr.sh scripts/make-openxr-portable.sh /source/scripts/
COPY shim/openxr_capture_shim.c /source/shim/openxr_capture_shim.c
COPY shim/monado_reference_space_compat.c /source/shim/monado_reference_space_compat.c

RUN chmod +x /source/scripts/build-openxr.sh /source/scripts/make-openxr-portable.sh \
    && /source/scripts/build-openxr.sh --prefix /opt/openxr --jobs "${JOBS}" \
    && /source/scripts/make-openxr-portable.sh /opt/openxr \
    && rm -rf /opt/openxr/src /opt/openxr/build

FROM scratch
COPY --from=builder /opt/openxr /openxr
CMD ["/openxr/bin/monado-service"]
