"""Build the optional native hot-path extensions.

``_native`` is a small portable C extension (buffer protocol + libm).  ``_cuda``
is an optional CUDA/CUVID extension compiled directly with ``nvcc`` when a
CUDA toolkit and ffmpeg development libraries are available; when they are not,
the extension is skipped and the pure Python/ffmpeg paths remain fully
functional.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext as _build_ext

extra_compile_args = []
if sys.platform.startswith("win"):
    extra_compile_args.append("/O2")
else:
    extra_compile_args.extend(["-O3", "-fno-math-errno"])

native = Extension(
    "openvrcardboard._native",
    sources=["openvrcardboard/_native.c"],
    extra_compile_args=extra_compile_args,
    libraries=[] if sys.platform.startswith("win") else ["m"],
    # Source checkouts work without a C compiler; the build simply falls back
    # to the pure Python implementations when compilation is unavailable.
    optional=True,
)

cuda = Extension(
    "openvrcardboard._cuda",
    sources=["openvrcardboard/_cuda.cu"],
    # Built by ``build_ext`` below using nvcc; setuptools does not compile
    # CUDA sources itself.
    optional=True,
)


def _warn(message: str) -> None:
    print(f"warning: {message}", file=sys.stderr)


def _find_nvcc() -> str:
    configured = os.environ.get("OPENVRCARDBOARD_NVCC", "").strip()
    if configured:
        return configured if Path(configured).is_file() else ""
    found = shutil.which("nvcc")
    if found:
        return found
    for candidate in (
        "/opt/cuda/bin/nvcc",
        "/usr/local/cuda/bin/nvcc",
        "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.0/bin/nvcc.exe",
    ):
        if Path(candidate).is_file():
            return candidate
    return ""


def _pkg_config_flags() -> tuple[list[str], list[str], list[str]] | None:
    pkg_config = shutil.which("pkg-config")
    if not pkg_config:
        return None
    try:
        cflags = subprocess.run(
            [pkg_config, "--cflags", "libavcodec", "libavutil"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        libs = subprocess.run(
            [pkg_config, "--libs", "libavcodec", "libavutil"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        libdirs = []
        for package in ("libavcodec", "libavutil"):
            value = subprocess.run(
                [pkg_config, "--variable=libdir", package],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            if value and value not in libdirs:
                libdirs.append(value)
    except (OSError, subprocess.CalledProcessError):
        return None
    return shlex.split(cflags), shlex.split(libs), libdirs


class build_ext(_build_ext):
    """Compile the CUDA extension with nvcc and everything else normally."""

    def build_extension(self, ext: Extension) -> None:
        if ext.name == "openvrcardboard._cuda":
            self._build_cuda(ext)
            return
        super().build_extension(ext)

    def _build_cuda(self, ext: Extension) -> None:
        require = os.environ.get("OPENVRCARDBOARD_REQUIRE_CUDA", "").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )

        def skip(message: str) -> None:
            if require:
                raise RuntimeError(message)
            _warn(f"{message}; skipping optional openvrcardboard._cuda")

        if not (sys.platform.startswith("linux") or sys.platform == "win32"):
            skip("CUDA extension is only built on Linux and Windows")
            return
        nvcc = _find_nvcc()
        if not nvcc:
            skip("CUDA toolkit (nvcc) not found")
            return
        flags = _pkg_config_flags()
        if flags is None:
            skip("libavcodec/libavutil development files (pkg-config) not found")
            return
        cflags, av_libs, av_libdirs = flags
        root = Path(__file__).resolve().parent
        source = root / ext.sources[0]
        if not source.is_file():
            skip(f"CUDA source {source} not found")
            return

        nvcc_path = Path(nvcc).resolve()
        cuda_root = nvcc_path.parent.parent
        include_dirs = [
            sysconfig.get_paths()["include"],
            str(cuda_root / "include"),
            *ext.include_dirs,
        ]
        output = Path(self.get_ext_fullpath(ext.name))
        output.parent.mkdir(parents=True, exist_ok=True)
        temp_output = output.with_name(output.name + ".tmp")

        cuda_lib_dirs = []
        for candidate in (
            cuda_root / "lib64",
            cuda_root / "lib",
            cuda_root / "lib64" / "stubs",
            Path("/usr/local/cuda/lib64"),
            Path("/usr/local/cuda/lib64/stubs"),
        ):
            if candidate.is_dir() and str(candidate) not in cuda_lib_dirs:
                cuda_lib_dirs.append(str(candidate))
        rpath_dirs = [
            directory
            for directory in [*av_libdirs, *cuda_lib_dirs]
            if directory in av_libdirs
            or directory.endswith(("lib64", "lib"))
            and "stubs" not in directory
        ]

        command = [
            nvcc,
            "-O3",
            "-std=c++17",
            "-shared",
            "-Xcompiler",
            "-fPIC",
            "--generate-code=arch=compute_75,code=sm_75",
            "--generate-code=arch=compute_75,code=compute_75",
        ]
        configured_arch = os.environ.get("OPENVRCARDBOARD_CUDA_ARCH", "").strip()
        if configured_arch:
            command.extend(["-arch", configured_arch])
        for directory in include_dirs:
            command.append(f"-I{directory}")
        command.extend(cflags)
        command.extend([str(source), "-o", str(temp_output)])
        command.extend(av_libs)
        for directory in cuda_lib_dirs:
            command.append(f"-L{directory}")
        for directory in av_libdirs:
            command.append(f"-L{directory}")
        command.extend(["-lcudart", "-lcuda"])
        for directory in rpath_dirs:
            command.extend(["-Xlinker", f"-rpath,{directory}"])

        try:
            completed = subprocess.run(command, capture_output=True, text=True)
        except OSError as exc:
            skip(f"could not run nvcc: {exc}")
            return
        if completed.returncode != 0:
            if temp_output.exists():
                temp_output.unlink()
            details = (completed.stderr or completed.stdout).strip()
            skip(f"could not build openvrcardboard._cuda: {details[-1200:]}")
            return
        os.replace(temp_output, output)


setup(ext_modules=[native, cuda], cmdclass={"build_ext": build_ext})
