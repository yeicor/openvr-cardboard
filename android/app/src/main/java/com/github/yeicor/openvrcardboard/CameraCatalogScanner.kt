package com.github.yeicor.openvrcardboard

import android.content.Context
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.media.MediaCodecInfo
import android.media.MediaCodecList
import android.media.MediaFormat
import android.os.SystemClock
import android.util.Log

/**
 * Enumerates a camera's standard and high-speed stream configurations and
 * keeps only the resolution/FPS combinations that an H.264 encoder on this
 * phone can accept. Catalogs are cached per camera ID so switching between
 * the rear and front cameras rescans only the newly selected camera.
 */
object CameraCatalogScanner {
    private const val TAG = "OpenVRCardboard"
    const val FACING_BACK = "back"
    const val FACING_FRONT = "front"

    private val cache = LinkedHashMap<String, CameraCatalog>()

    /** Resolve a rear/front camera selector to a Camera2 camera ID. */
    fun cameraIdFor(context: Context, facing: String): String? {
        val manager = try {
            context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
        } catch (_: Exception) {
            return null
        }
        val ids = try {
            manager.cameraIdList
        } catch (_: Exception) {
            return null
        }
        if (ids.isEmpty()) return null
        val wanted = if (facing == FACING_FRONT) {
            CameraCharacteristics.LENS_FACING_FRONT
        } else {
            CameraCharacteristics.LENS_FACING_BACK
        }
        ids.firstOrNull { id ->
            try {
                manager.getCameraCharacteristics(id).get(CameraCharacteristics.LENS_FACING) ==
                    wanted
            } catch (_: Exception) {
                false
            }
        }?.let { return it }
        // Fall back to the first camera only when the requested facing is the
        // rear camera/default selector; a missing front camera stays absent.
        m("camera facing $facing unavailable; using default first camera")
        return if (facing == FACING_FRONT) null else ids.first()
    }

    fun facingForCamera(context: Context, cameraId: String): String? {
        val manager = try {
            context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
        } catch (_: Exception) {
            return null
        }
        return try {
            when (manager.getCameraCharacteristics(cameraId)
                .get(CameraCharacteristics.LENS_FACING)
            ) {
                CameraCharacteristics.LENS_FACING_FRONT -> FACING_FRONT
                CameraCharacteristics.LENS_FACING_BACK -> FACING_BACK
                else -> null
            }
        } catch (_: Exception) {
            null
        }
    }

    fun scan(context: Context): CameraCatalog =
        scan(context, cameraIdFor(context, FACING_BACK))

    fun scan(context: Context, cameraId: String?): CameraCatalog {
        val appContext = context.applicationContext
        val id = cameraId?.takeIf { it.isNotBlank() } ?: return CameraModes.fallbackCatalog
        synchronized(this) {
            cache[id]?.let { return it }
        }
        val started = SystemClock.elapsedRealtime()
        val scanned = try {
            scanNow(appContext, id)
        } catch (exc: Exception) {
            Log.w(TAG, "camera $id catalog scan failed: ${exc.message ?: exc}")
            null
        }
        val catalog = if (scanned == null || scanned.isEmpty) {
            CameraModes.fallbackCatalog
        } else {
            scanned
        }
        Log.i(
            TAG,
            "camera $id catalog (${SystemClock.elapsedRealtime() - started} ms): " +
                catalog.resolutions.joinToString("; ") { resolution ->
                    "${resolution.label}@" + resolution.frameRates.joinToString("/")
                },
        )
        // Never cache the fallback catalog: a transient camera-service or
        // encoder query failure must not mask real hardware capabilities for
        // the rest of the process lifetime.
        if (scanned != null && !scanned.isEmpty) {
            synchronized(this) {
                cache[id] = scanned
            }
        }
        return catalog
    }

    /** Return a previously scanned catalog without touching the camera service. */
    fun cached(cameraId: String?): CameraCatalog? {
        val id = cameraId?.takeIf { it.isNotBlank() } ?: return null
        synchronized(this) {
            return cache[id]
        }
    }

    /** Force a fresh hardware capability scan for one camera. */
    fun invalidate(cameraId: String) {
        synchronized(this) {
            cache.remove(cameraId)
        }
    }

    fun clearCache() {
        synchronized(this) {
            cache.clear()
        }
    }

    private fun m(message: String) {
        Log.w(TAG, message)
    }

    private fun scanNow(context: Context, cameraId: String): CameraCatalog? {
        val manager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val characteristics = manager.getCameraCharacteristics(cameraId)
        val map = characteristics.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
            ?: return null
        val aeRanges = characteristics
            .get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
            ?.map { it.lower..it.upper }
            .orEmpty()
        val standardSizes = map.getOutputSizes(SurfaceTexture::class.java)
            ?.map { size ->
                val duration = map.getOutputMinFrameDuration(
                    SurfaceTexture::class.java,
                    size,
                )
                val maxFps = if (duration > 0L) {
                    (1_000_000_000L / duration).toInt().coerceIn(1, 480)
                } else {
                    30
                }
                CameraSizeSupport(size.width, size.height, maxFps)
            }
            .orEmpty()
        val highSpeedSizes = map.highSpeedVideoSizes
            ?.map { size ->
                val ranges = map.getHighSpeedVideoFpsRangesFor(size)
                    ?.map { it.lower..it.upper }
                    .orEmpty()
                HighSpeedCaptureSupport(size.width, size.height, ranges)
            }
            .orEmpty()
        val encoders = avcEncoders()
        val catalog = CameraModes.buildCatalog(
            standardSizes = standardSizes,
            aeRanges = aeRanges,
            highSpeedSizes = highSpeedSizes,
        ) { width, height, fps ->
            encoders.any { supports(it, width, height, fps) }
        }
        return if (catalog.isEmpty) null else catalog
    }

    private fun avcEncoders(): List<MediaCodecInfo.VideoCapabilities> {
        val result = mutableListOf<MediaCodecInfo.VideoCapabilities>()
        try {
            for (info in MediaCodecList(MediaCodecList.REGULAR_CODECS).codecInfos) {
                if (!info.isEncoder) continue
                if (info.supportedTypes.none {
                        it.equals(MediaFormat.MIMETYPE_VIDEO_AVC, ignoreCase = true)
                    }
                ) {
                    continue
                }
                val capabilities = try {
                    info.getCapabilitiesForType(MediaFormat.MIMETYPE_VIDEO_AVC)
                } catch (_: Exception) {
                    continue
                }
                capabilities.videoCapabilities?.let { result.add(it) }
            }
        } catch (_: Exception) {
        }
        return result
    }

    private fun supports(
        capabilities: MediaCodecInfo.VideoCapabilities,
        width: Int,
        height: Int,
        fps: Int,
    ): Boolean = try {
        capabilities.isSizeSupported(width, height) &&
            capabilities.areSizeAndRateSupported(width, height, fps.toDouble())
    } catch (_: Exception) {
        false
    }
}
