package com.github.yeicor.openvrcardboard

/**
 * Shared camera resolution/FPS fallback ladder.
 *
 * Keep the default entries in sync with `protocol/camera_modes.txt` and the
 * desktop `openvrcardboard.camera_modes` module. A camera first tries the
 * requested target, then resumes at the canonical entry closest to that
 * target. Capture implementations add their own final "whatever the camera
 * accepts" mode.
 */
data class CameraModeRequest(
    val width: Int,
    val height: Int,
    val fps: Int,
)

data class CameraResolution(
    val width: Int,
    val height: Int,
    val label: String,
) {
    fun mode(fps: Int): CameraModeRequest = CameraModeRequest(width, height, fps)
}

/** One resolution and the frame rates the camera + H.264 encoder support. */
data class CameraResolutionOption(
    val width: Int,
    val height: Int,
    val frameRates: List<Int>,
) {
    val label: String
        get() = "${width}×${height}"

    fun mode(fps: Int): CameraModeRequest = CameraModeRequest(width, height, fps)
}

/** Supported resolution/FPS options enumerated from the phone's hardware. */
class CameraCatalog(val resolutions: List<CameraResolutionOption>) {
    val isEmpty: Boolean
        get() = resolutions.isEmpty()

    val modes: List<CameraModeRequest>
        get() = resolutions.flatMap { resolution ->
            resolution.frameRates.map { resolution.mode(it) }
        }

    val defaultResolution: CameraResolutionOption
        get() = resolutions.firstOrNull()
            ?: CameraResolutionOption(1280, 720, listOf(240))

    val defaultMode: CameraModeRequest
        get() {
            val resolution = resolutions.firstOrNull() ?: return CameraModes.DEFAULT_MODE
            return resolution.mode(preferredFps(resolution))
        }

    fun resolution(width: Int, height: Int): CameraResolutionOption? =
        resolutions.firstOrNull { it.width == width && it.height == height }

    fun frameRates(width: Int, height: Int): List<Int> =
        resolution(width, height)?.frameRates.orEmpty()

    /**
     * Return the exact persisted/intent selection when this phone supports
     * it, otherwise the best supported mode for that resolution (or the
     * catalog's overall best mode when the resolution is unsupported too).
     */
    fun selectionOrDefault(width: Int, height: Int, fps: Int): CameraModeRequest {
        val resolution = resolution(width, height)
            ?: resolutions.firstOrNull()
            ?: return CameraModes.DEFAULT_MODE
        val rate = resolution.frameRates.firstOrNull { it == fps }
            ?: preferredFps(resolution)
        return resolution.mode(rate)
    }

    private fun preferredFps(resolution: CameraResolutionOption): Int {
        for (mode in CameraModes.DEFAULT_MODES) {
            if (mode.width == resolution.width &&
                mode.height == resolution.height &&
                mode.fps in resolution.frameRates
            ) {
                return mode.fps
            }
        }
        return resolution.frameRates.firstOrNull() ?: CameraModes.DEFAULT_FPS
    }
}

/** Raw standard (non-high-speed) camera size capability. */
data class CameraSizeSupport(
    val width: Int,
    val height: Int,
    val maxFps: Int,
)

/** Raw Camera2 high-speed size and its advertised FPS ranges. */
data class HighSpeedCaptureSupport(
    val width: Int,
    val height: Int,
    val fpsRanges: List<IntRange>,
)

object CameraModes {
    val DEFAULT_MODES: List<CameraModeRequest> = listOf(
        CameraModeRequest(1920, 1080, 240),
        CameraModeRequest(1280, 720, 240),
        CameraModeRequest(1920, 1080, 120),
        CameraModeRequest(1280, 720, 120),
        CameraModeRequest(1920, 1080, 90),
        CameraModeRequest(1280, 720, 90),
        CameraModeRequest(1920, 1080, 60),
        CameraModeRequest(1280, 720, 60),
        CameraModeRequest(1920, 1080, 30),
        CameraModeRequest(1280, 720, 30),
    )
    val DEFAULT_MODE: CameraModeRequest = DEFAULT_MODES.first()

    /**
     * User-selectable camera modes shown in the phone UI. The order is best
     * first, so the default selection is the top of the shared ladder
     * (1920x1080 at 240 fps). Unsupported modes fall back through [attempts].
     */
    val RESOLUTIONS: List<CameraResolution> = listOf(
        CameraResolution(1920, 1080, "1080p"),
        CameraResolution(1280, 720, "720p"),
    )
    val FRAME_RATES: List<Int> = listOf(240, 120, 90, 60, 30)
    val DEFAULT_RESOLUTION: CameraResolution = RESOLUTIONS.first()
    val DEFAULT_FPS: Int = FRAME_RATES.first()

    /**
     * Fallback options used only when the device camera or encoder cannot be
     * queried (for example on an emulator/CI image without a camera). Real
     * devices use [buildCatalog] with their Camera2 and encoder capabilities.
     */
    val fallbackCatalog: CameraCatalog = CameraCatalog(
        listOf(
            CameraResolutionOption(
                1920,
                1080,
                listOf(240, 120, 90, 60, 30),
            ),
            CameraResolutionOption(
                1280,
                720,
                listOf(240, 120, 90, 60, 30),
            ),
        ),
    )

    /**
     * Intersect the camera's standard/high-speed configurations with the
     * H.264 encoder capabilities and return all usable modes.
     *
     * Standard frame rates come from the available AE target FPS ranges (the
     * fixed/upper rate of each range), capped by the size's minimum frame
     * duration. High-speed frame rates come from the camera's high-speed FPS
     * ranges. Resolutions stay grouped and are ordered best-first: the shared
     * ladder preference wins, then higher pixel counts. Frame rates within a
     * resolution are ordered highest-first.
     */
    fun buildCatalog(
        standardSizes: List<CameraSizeSupport>,
        aeRanges: List<IntRange>,
        highSpeedSizes: List<HighSpeedCaptureSupport>,
        encoderSupports: (width: Int, height: Int, fps: Int) -> Boolean,
    ): CameraCatalog {
        val standardRates = aeRanges
            .map { it.last }
            .filter { it > 0 }
            .distinct()
            .sortedDescending()
        val modes = LinkedHashMap<Pair<Int, Int>, MutableSet<Int>>()

        fun record(width: Int, height: Int, fps: Int) {
            if (width <= 0 || height <= 0 || fps <= 0) return
            modes.getOrPut(width to height) { linkedSetOf() }.add(fps)
        }

        for (size in standardSizes) {
            if (size.width <= 0 || size.height <= 0) continue
            val rates = if (standardRates.isNotEmpty()) {
                standardRates
            } else {
                FRAME_RATES.filter { size.maxFps <= 0 || it <= size.maxFps }
                    .ifEmpty { listOf(size.maxFps).filter { it > 0 } }
            }
            for (fps in rates) {
                if (size.maxFps > 0 && fps > size.maxFps) continue
                if (encoderSupports(size.width, size.height, fps)) {
                    record(size.width, size.height, fps)
                }
            }
        }
        for (highSpeed in highSpeedSizes) {
            if (highSpeed.width <= 0 || highSpeed.height <= 0) continue
            val rates = highSpeed.fpsRanges
                .map { it.last }
                .filter { it > 0 }
                .distinct()
            for (fps in rates) {
                if (encoderSupports(highSpeed.width, highSpeed.height, fps)) {
                    record(highSpeed.width, highSpeed.height, fps)
                }
            }
        }
        if (modes.isEmpty()) return CameraCatalog(emptyList())

        val supported = modes.flatMap { (key, rates) ->
            rates.map { CameraModeRequest(key.first, key.second, it) }
        }
        val best = DEFAULT_MODES.firstOrNull { it in supported }
            ?: supported.sortedWith(
                compareByDescending<CameraModeRequest> { it.fps }
                    .thenByDescending { it.width.toLong() * it.height }
                    .thenByDescending { it.width }
                    .thenByDescending { it.height },
            ).first()
        val canonicalResolutions = DEFAULT_MODES
            .map { it.width to it.height }
            .distinct()
        val resolutions = modes.map { (key, rates) ->
            CameraResolutionOption(key.first, key.second, rates.sortedDescending())
        }.sortedWith(
            compareBy<CameraResolutionOption> { resolution ->
                when {
                    resolution.width == best.width &&
                        resolution.height == best.height -> 0
                    else -> {
                        val index = canonicalResolutions.indexOf(
                            resolution.width to resolution.height,
                        )
                        if (index >= 0) index + 1 else canonicalResolutions.size + 1
                    }
                }
            }
                .thenByDescending { it.width.toLong() * it.height }
                .thenByDescending { it.width }
                .thenByDescending { it.height },
        )
        return CameraCatalog(resolutions)
    }

    fun fpsLabel(fps: Int): String = "$fps fps"

    /**
     * Return the selection matching the persisted or intent-provided values,
     * falling back to the best mode for anything unsupported.
     */
    fun selectionOrDefault(width: Int, height: Int, fps: Int): CameraModeRequest =
        fallbackCatalog.selectionOrDefault(width, height, fps)

    /**
     * Return the target followed by the canonical fallback modes.
     *
     * The fallback starts at the ladder entry closest to the target among
     * modes that do not exceed its resolution or frame rate. That keeps a
     * manual 720p60 request from retrying 1080p120 while still giving the
     * requested target one chance before falling back.
     */
    fun attempts(target: CameraModeRequest?): List<CameraModeRequest> {
        if (target == null ||
            target.width <= 0 ||
            target.height <= 0 ||
            target.fps <= 0
        ) {
            return DEFAULT_MODES
        }

        val attempts = mutableListOf(target)
        val eligible = DEFAULT_MODES.filter {
            it.width <= target.width &&
                it.height <= target.height &&
                it.fps <= target.fps
        }
        if (eligible.isEmpty()) return attempts

        val closest = eligible.minByOrNull { distance(it, target) } ?: return attempts
        val start = eligible.indexOf(closest)
        for (mode in eligible.drop(start)) {
            if (mode != target && mode !in attempts) attempts.add(mode)
        }
        return attempts
    }

    private fun distance(mode: CameraModeRequest, target: CameraModeRequest): Double {
        return kotlin.math.abs(mode.width - target.width).toDouble() /
            maxOf(target.width, 1) +
            kotlin.math.abs(mode.height - target.height).toDouble() /
            maxOf(target.height, 1) +
            kotlin.math.abs(mode.fps - target.fps).toDouble() /
            maxOf(target.fps, 1)
    }
}
