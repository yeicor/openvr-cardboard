package com.github.yeicor.openvrcardboard

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.ImageFormat
import android.graphics.SurfaceTexture
import android.hardware.HardwareBuffer
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraConstrainedHighSpeedCaptureSession
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.params.StreamConfigurationMap
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaCodecList
import android.media.ImageReader
import android.media.MediaFormat
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import android.util.Range
import android.util.Size
import android.view.Surface
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okio.ByteString
import okio.ByteString.Companion.toByteString
import org.json.JSONObject
import java.net.InetAddress
import java.net.InetSocketAddress
import java.nio.ByteBuffer
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.abs

/**
 * Camera-mode client: captures the selected Camera2 camera (rear by default,
 * or the front camera), encodes H.264 with MediaCodec and uploads Annex-B
 * access units to the desktop.
 *
 * The stream targets the resolution and frame rate selected in the phone UI
 * (the best supported mode by default), trying the requested mode first and
 * then falling back down the shared ladder. It uses a constrained high-speed
 * session when the device only exposes the rate there. Only the newest frames
 * are kept; if the network falls behind the queue is cleared and a keyframe
 * is requested so the decoder never receives a broken reference chain.
 */
class CameraStreamer(
    private val host: String,
    private val port: Int,
    private val token: String,
    private val listener: Listener,
    requestedMode: CameraModeRequest = CameraModes.DEFAULT_MODE,
    private val cameraId: String? = null,
    private val useTcp: Boolean = false,
) {
    interface Listener {
        fun onCameraStatus(message: String)
        fun onCameraError(message: String)
        fun onCameraFormat(width: Int, height: Int, fps: Int)
    }

    private companion object {
        const val TAG = "OpenVRCardboard"
        const val MAX_QUEUE = 24
        const val MAX_WEBSOCKET_QUEUE_BYTES = 2L * 1024L * 1024L
        const val DEFAULT_BITRATE_MBPS = 40.0
        const val MIN_BITRATE_MBPS = 1.0
        const val MAX_BITRATE_MBPS = 200.0
        const val RECONNECT_MS = 2500L
        const val FATAL_RECONNECT_MS = 10_000L
        const val MODE_RETRY_MS = 250L
        const val RTP_FEEDBACK_TIMEOUT_NS = 1_500_000_000L
        // All camera/encoder teardown and setup runs on one serial worker so
        // the UI thread never joins threads or configures MediaCodec, and a
        // restart cannot race the previous camera close.
        private val pipelineExecutor = Executors.newSingleThreadExecutor { runnable ->
            Thread(runnable, "openvrcardboard-camera-pipeline").apply {
                isDaemon = true
            }
        }
    }

    private data class CameraMode(
        val size: Size,
        val fps: Int,
        val fpsRange: Range<Int>?,
        val highSpeed: Boolean,
    )

    private data class ModeAttempt(
        val mode: CameraMode,
        val encoder: EncoderChoice,
    )

    private data class EncoderChoice(
        val name: String,
        val maxFps: Int,
        val supportsSize: Boolean,
    )

    private data class EncodedFrame(
        val payload: ByteArray,
        val keyframe: Boolean,
        val presentationTimeUs: Long,
    )

    private data class EncoderCandidate(
        val name: String,
        val video: MediaCodecInfo.VideoCapabilities,
    )

    private val running = AtomicBoolean(false)
    private val pipelineStarted = AtomicBoolean(false)
    private val pipelineGeneration = AtomicLong(0)
    private val connectionGeneration = AtomicLong(0)
    // Some devices advertise constrained high-speed modes that the camera HAL
    // cannot actually start (observed as ERROR_CAMERA_DEVICE). Retry with a
    // standard capture session instead of reconnecting in a loop forever.
    private val highSpeedDisabled = AtomicBoolean(false)
    private val disconnecting = AtomicBoolean(false)
    private val mainHandler = Handler(Looper.getMainLooper())
    @Volatile
    private var webSocket: WebSocket? = null
    private var client: OkHttpClient? = null
    private var reconnect: Runnable? = null

    private var cameraThread: HandlerThread? = null
    private var cameraHandler: Handler? = null
    private var encoderThread: Thread? = null
    private var senderThread: Thread? = null

    private var cameraDevice: CameraDevice? = null
    private var captureSession: CameraCaptureSession? = null
    @Volatile
    private var encoder: MediaCodec? = null
    private var inputSurface: Surface? = null
    private var previewReader: ImageReader? = null
    private var codecConfig = ByteArray(0)

    private val encoding = AtomicBoolean(false)
    private val queueLock = Object()
    private val sendQueue = CameraSendQueue<EncodedFrame>(MAX_QUEUE)

    private var sequence = 0
    private val encodedFrames = AtomicLong(0)
    private val sentFrames = AtomicLong(0)
    private var encoderCandidates: List<EncoderCandidate>? = null
    private var selectedWidth = 0
    private var selectedHeight = 0
    private var selectedFps = 0
    private val requestedMode: CameraModeRequest = requestedMode.takeIf {
        it.width > 0 && it.height > 0 && it.fps > 0
    } ?: CameraModes.DEFAULT_MODE
    private var modeAttempts: List<ModeAttempt> = emptyList()
    private var modeAttemptIndex = 0
    private var sensorRotation = 0
    private var horizontalFovDeg = 0.0
    private var cameraFacingLabel = "rear"
    @Volatile
    private var bitrateMbps = DEFAULT_BITRATE_MBPS
    @Volatile
    private var cameraTransport = "websocket"
    @Volatile
    private var cameraUdpPort = 0
    @Volatile
    private var udpSender: RtpUdpSender? = null
    private val rtpAllowed: Boolean = !useTcp && !DesktopEndpoint.isLoopback(host)
    private var statsAt = 0L
    private val statsFrames = AtomicLong(0)
    @Volatile
    private var lastError = ""

    fun start() {
        if (running.getAndSet(true)) return
        statsAt = SystemClock.elapsedRealtime()
        statsFrames.set(0)
        connect()
    }

    /**
     * Stop the stream and camera pipeline. The expensive teardown runs on the
     * serial pipeline worker; [completion] fires after the camera and encoder
     * are fully closed (on that worker thread), so a restart can wait for it
     * without ever blocking the UI thread.
     */
    fun stop(completion: (() -> Unit)? = null) {
        if (!running.getAndSet(false)) {
            completion?.invoke()
            return
        }
        connectionGeneration.incrementAndGet()
        mainHandler.removeCallbacksAndMessages(null)
        reconnect = null
        disconnecting.set(false)
        modeAttempts = emptyList()
        modeAttemptIndex = 0
        closeUdpSender()
        val socket = webSocket
        webSocket = null
        try {
            socket?.cancel()
        } catch (_: Exception) {
        }
        val http = client
        client = null
        try {
            http?.dispatcher?.executorService?.shutdown()
            http?.connectionPool?.evictAll()
        } catch (_: Exception) {
        }
        synchronized(queueLock) {
            sendQueue.clear()
            queueLock.notifyAll()
        }
        listener.onCameraStatus("Camera stopped")
        requestTeardown(completion)
    }

    // ------------------------------------------------------------------
    // WebSocket
    // ------------------------------------------------------------------
    private fun buildUrl(): String = DesktopEndpoint.webSocketUrl(
        host,
        port,
        "/camera",
        token,
    )

    private fun connect() {
        if (!running.get()) return
        val generation = connectionGeneration.incrementAndGet()
        reconnect = null
        lastError = ""
        closeUdpSender()
        cameraTransport = "websocket"
        cameraUdpPort = 0
        val request = try {
            Request.Builder().url(buildUrl()).build()
        } catch (error: Exception) {
            val message = "Camera address error: ${error.message ?: error}"
            lastError = message
            listener.onCameraError(message)
            return
        }
        // Reuse the HTTP client across reconnects so dispatcher threads and
        // pooled connections are not rebuilt on every retry.
        val http = client ?: OkHttpClient.Builder()
            .pingInterval(10, TimeUnit.SECONDS)
            .connectTimeout(5, TimeUnit.SECONDS)
            .readTimeout(0, TimeUnit.MILLISECONDS)
            .build()
            .also { client = it }
        webSocket = http.newWebSocket(request, socketListener(generation))
        listener.onCameraStatus(
            "Connecting to ${DesktopEndpoint.displayAddress(host, port)}…",
        )
    }

    private fun isConnectionCurrent(generation: Long): Boolean =
        running.get() && connectionGeneration.get() == generation

    private fun socketListener(generation: Long) = object : WebSocketListener() {
        override fun onOpen(webSocket: WebSocket, response: okhttp3.Response) {
            if (!isConnectionCurrent(generation)) {
                webSocket.close(1000, "superseded")
                return
            }
            Log.i(TAG, "camera websocket connected")
            // The welcome message may carry the configured bitrate. Start the
            // camera promptly even if the desktop is an older build.
            mainHandler.postDelayed({
                if (isConnectionCurrent(generation)) startPipelineIfNeeded()
            }, 1500)
        }

        override fun onMessage(webSocket: WebSocket, text: String) {
            if (!isConnectionCurrent(generation)) return
            try {
                val payload = JSONObject(text)
                when (payload.optString("type")) {
                    "camera_welcome" -> {
                        if (payload.has("bitrate_mbps")) {
                            val requested = payload.optDouble(
                                "bitrate_mbps",
                                DEFAULT_BITRATE_MBPS,
                            )
                            if (requested.isFinite()) {
                                bitrateMbps = requested.coerceIn(
                                    MIN_BITRATE_MBPS,
                                    MAX_BITRATE_MBPS,
                                )
                            }
                        }
                        val transport = payload.optString(
                            "camera_transport",
                            "websocket",
                        ).lowercase()
                        val udpPort = payload.optInt("camera_udp_port", 0)
                        if (rtpAllowed && transport == "rtp_udp" && udpPort in 1..65535) {
                            cameraTransport = "rtp_udp"
                            cameraUdpPort = udpPort
                        } else {
                            cameraTransport = "websocket"
                            cameraUdpPort = 0
                        }
                        // Resolution and FPS come from the phone's own
                        // supported-mode dropdowns; the bitrate above stays
                        // desktop-controlled.
                        mainHandler.post {
                            if (isConnectionCurrent(generation)) startPipelineIfNeeded()
                        }
                    }
                    "camera_request_keyframe" -> requestKeyframe()
                    "error" -> {
                        lastError = payload.optString("message", "desktop error")
                        listener.onCameraError(lastError)
                    }
                }
            } catch (_: Exception) {
            }
        }

        override fun onMessage(webSocket: WebSocket, bytes: ByteString) = Unit

        override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
            webSocket.close(1000, null)
        }

        override fun onClosed(webSocket: WebSocket, code: Int, reason: String) {
            if (!isConnectionCurrent(generation)) return
            val detail = reason.trim().ifEmpty { "desktop closed the camera stream" }
            handleDisconnect(detail)
        }

        override fun onFailure(webSocket: WebSocket, t: Throwable, response: okhttp3.Response?) {
            if (!isConnectionCurrent(generation)) return
            val code = response?.code
            if (code == 401 || code == 403) {
                lastError = DesktopControl.PAIRING_EXPIRED_MESSAGE
                listener.onCameraError(lastError)
                return
            }
            val suffix = if (code != null) " (HTTP $code)" else ""
            handleDisconnect((t.message ?: "camera connection failed") + suffix)
        }
    }

    private fun handleDisconnect(message: String, retryDelayMs: Long = RECONNECT_MS) {
        if (!running.get()) return
        if (!disconnecting.compareAndSet(false, true)) return
        val generation = connectionGeneration.incrementAndGet()
        mainHandler.removeCallbacksAndMessages(null)
        reconnect = null
        modeAttempts = emptyList()
        modeAttemptIndex = 0
        closeUdpSender()
        cameraTransport = "websocket"
        cameraUdpPort = 0
        val socket = webSocket
        webSocket = null
        try {
            socket?.cancel()
        } catch (_: Exception) {
        }
        if (message != lastError) {
            lastError = message
            listener.onCameraError(message)
        }
        requestTeardown {
            mainHandler.post {
                if (!running.get() ||
                    connectionGeneration.get() != generation
                ) {
                    return@post
                }
                val retry = Runnable {
                    reconnect = null
                    disconnecting.set(false)
                    if (running.get() &&
                        connectionGeneration.get() == generation
                    ) {
                        connect()
                    }
                }
                reconnect = retry
                mainHandler.postDelayed(retry, retryDelayMs)
            }
        }
    }

    // ------------------------------------------------------------------
    // Pipeline
    // ------------------------------------------------------------------
    private fun startPipelineIfNeeded() {
        if (!running.get()) return
        if (!pipelineStarted.compareAndSet(false, true)) return
        val generation = pipelineGeneration.incrementAndGet()
        pipelineExecutor.execute {
            if (!pipelineCurrent(generation) || !pipelineStarted.get()) return@execute
            try {
                openCamera(generation)
            } catch (exc: Exception) {
                // A stop or a newer pipeline invalidates this queued attempt
                // even if `running` became true again for a new session.
                if (!pipelineCurrent(generation)) return@execute
                val message = "camera setup failed: ${exc.message ?: exc}"
                val fatal = isFatalCameraError(message)
                if (!retryNextMode(message, fatal)) {
                    pipelineStarted.set(false)
                    handleDisconnect(
                        message,
                        if (fatal) FATAL_RECONNECT_MS else RECONNECT_MS,
                    )
                }
            }
        }
    }

    private fun openCamera(generation: Long) {
        // Closing a camera is asynchronous. A generation token lets a late
        // onOpened/onConfigured callback close itself instead of resurrecting
        // a stopped pipeline or leaking the camera after a quick restart.
        val context = AppContextHolder.context
        if (context.checkSelfPermission(Manifest.permission.CAMERA) !=
            PackageManager.PERMISSION_GRANTED
        ) {
            throw IllegalStateException("camera permission was not granted")
        }
        val manager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val availableIds = manager.cameraIdList
        val requestedId = cameraId?.trim().orEmpty()
        val selectedId = if (requestedId.isNotEmpty() && requestedId in availableIds) {
            requestedId
        } else {
            availableIds.firstOrNull { id ->
                manager.getCameraCharacteristics(id).get(CameraCharacteristics.LENS_FACING) ==
                    CameraCharacteristics.LENS_FACING_BACK
            } ?: availableIds.firstOrNull()
                ?: throw IllegalStateException("no camera is available")
        }
        val characteristics = manager.getCameraCharacteristics(selectedId)
        cameraFacingLabel = when (characteristics.get(CameraCharacteristics.LENS_FACING)) {
            CameraCharacteristics.LENS_FACING_FRONT -> "front"
            CameraCharacteristics.LENS_FACING_BACK -> "rear"
            else -> "camera"
        }
        sensorRotation = characteristics.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 0
        horizontalFovDeg = horizontalFov(characteristics)
        val map = characteristics.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
            ?: throw IllegalStateException("camera has no stream configuration")
        if (modeAttempts.isEmpty()) {
            modeAttempts = buildModeAttempts(characteristics, map)
            modeAttemptIndex = 0
        }
        if (modeAttemptIndex !in modeAttempts.indices) {
            modeAttemptIndex = 0
        }
        val attempt = modeAttempts[modeAttemptIndex]
        val mode = attempt.mode
        val encoderChoice = attempt.encoder
        selectedWidth = mode.size.width
        selectedHeight = mode.size.height
        selectedFps = mode.fps
        Log.i(
            TAG,
            "camera mode $selectedWidth×$selectedHeight @ $selectedFps fps " +
                "(highSpeed=${mode.highSpeed}, range=${mode.fpsRange})",
        )
        listener.onCameraFormat(selectedWidth, selectedHeight, selectedFps)

        val (codec, surface) = createEncoder(
            encoderChoice,
            selectedWidth,
            selectedHeight,
            selectedFps,
        )
        if (!pipelineCurrent(generation)) {
            try {
                codec.stop()
            } catch (_: Exception) {
            }
            try {
                codec.release()
            } catch (_: Exception) {
            }
            try {
                surface.release()
            } catch (_: Exception) {
            }
            return
        }
        encoder = codec
        inputSurface = surface
        codecConfig = ByteArray(0)
        encoding.set(true)
        startEncoderThread(codec, generation)
        startSenderThread(generation)

        val thread = HandlerThread("openvrcardboard-camera").apply { start() }
        cameraThread = thread
        val handler = Handler(thread.looper)
        cameraHandler = handler

        val outputs = mutableListOf<Surface>()
        if (mode.highSpeed) {
            // Constrained high-speed capture only runs 3A and produces a real
            // image when it has both a preview and a recording target. The
            // preview ImageReader must be listed first so the HAL selects the
            // preview+video high-speed pipeline that accepts the encoder
            // surface, and it is drained here so buffers are not exhausted.
            try {
                val reader = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    ImageReader.newInstance(
                        selectedWidth,
                        selectedHeight,
                        ImageFormat.PRIVATE,
                        2,
                        HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE,
                    )
                } else {
                    ImageReader.newInstance(
                        selectedWidth,
                        selectedHeight,
                        ImageFormat.PRIVATE,
                        2,
                    )
                }
                reader.setOnImageAvailableListener({ imageReader ->
                    try {
                        imageReader.acquireLatestImage()?.close()
                    } catch (_: Exception) {
                    }
                }, handler)
                previewReader = reader
                outputs.add(reader.surface)
            } catch (exc: Exception) {
                failPipeline(mode, "camera preview failed: ${exc.message ?: exc}")
                return
            }
        }
        outputs.add(surface)

        val stateCallback = object : CameraDevice.StateCallback() {
            override fun onOpened(device: CameraDevice) {
                if (!pipelineCurrent(generation)) {
                    device.close()
                    return
                }
                cameraDevice = device
                try {
                    createSession(device, outputs, mode, generation)
                } catch (exc: Exception) {
                    failPipeline(mode, "camera session failed: ${exc.message ?: exc}")
                }
            }

            override fun onDisconnected(device: CameraDevice) {
                device.close()
                if (cameraDevice === device) cameraDevice = null
                if (!pipelineCurrent(generation)) return
                reportError("camera disconnected")
                handleDisconnect("camera disconnected")
            }

            override fun onError(device: CameraDevice, error: Int) {
                device.close()
                if (cameraDevice === device) cameraDevice = null
                if (!pipelineCurrent(generation)) return
                failPipeline(mode, cameraErrorMessage(error))
            }
        }
        if (!pipelineCurrent(generation)) return
        manager.openCamera(selectedId, stateCallback, handler)

        if (!pipelineCurrent(generation)) return
        try {
            webSocket?.send(
                JSONObject()
                    .put("type", "camera_hello")
                    .put("protocol", 1)
                    .put("name", "${Build.MANUFACTURER} ${Build.MODEL}")
                    .put("device", "${Build.MANUFACTURER} ${Build.MODEL}")
                    .put("camera_id", selectedId)
                    .put(
                        "camera_name",
                        "${Build.MANUFACTURER} ${Build.MODEL} $cameraFacingLabel camera",
                    )
                    .put("width", selectedWidth)
                    .put("height", selectedHeight)
                    .put("fps", selectedFps)
                    .put("codec", "h264")
                    .put("rotation", sensorRotation)
                    .put("hfov_deg", horizontalFovDeg)
                    .put("bitrate_mbps", bitrateMbps)
                    .toString(),
            )
        } catch (_: Exception) {
        }
        listener.onCameraStatus(
            "${cameraFacingLabel.replaceFirstChar { it.uppercase() }} camera $selectedId: " +
                "$selectedWidth×$selectedHeight @ $selectedFps fps " +
                "(${bitrateMbps.toInt()} Mbps, rotation $sensorRotation°)",
        )
    }

    /**
     * Estimate the horizontal field of view from the back camera's focal
     * length and physical sensor width. The desktop uses it to build a pinhole
     * model for marker PnP instead of assuming the webcam's calibration.
     */
    private fun horizontalFov(characteristics: CameraCharacteristics): Double {
        return try {
            val focal = characteristics
                .get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)
                ?.firstOrNull()
                ?: return 0.0
            val sensorWidth = characteristics
                .get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
                ?.width
                ?: return 0.0
            if (focal <= 0.0f || sensorWidth <= 0.0f) return 0.0
            Math.toDegrees(2.0 * kotlin.math.atan(sensorWidth / (2.0 * focal)))
        } catch (_: Exception) {
            0.0
        }
    }

    private fun encoderCandidates(): List<EncoderCandidate> {
        encoderCandidates?.let { return it }
        val result = mutableListOf<EncoderCandidate>()
        try {
            val codecs = MediaCodecList(MediaCodecList.REGULAR_CODECS)
            for (info in codecs.codecInfos) {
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
                val video = capabilities.videoCapabilities ?: continue
                result.add(EncoderCandidate(info.name, video))
            }
        } catch (_: Exception) {
        }
        encoderCandidates = result
        return result
    }

    private fun chooseEncoder(
        width: Int,
        height: Int,
        desiredFps: Int = 60,
    ): EncoderChoice {
        var fallback: EncoderChoice? = null
        var best: EncoderChoice? = null
        for (candidate in encoderCandidates()) {
            val supported = try {
                candidate.video.isSizeSupported(width, height)
            } catch (_: Exception) {
                false
            }
            if (!supported) continue
            val maxFps = try {
                candidate.video.getSupportedFrameRatesFor(width, height).upper.toInt()
            } catch (_: Exception) {
                continue
            }.coerceIn(1, 240)
            val choice = EncoderChoice(candidate.name, maxFps, supportsSize = true)
            if (fallback == null) fallback = choice
            // Prefer the first platform-ranked encoder that can sustain
            // the target rate, then the fastest remaining one. Platform
            // order keeps hardware codecs ahead of software when their
            // limits are equal.
            if (maxFps >= desiredFps) return choice
            if (best == null || maxFps > best.maxFps) best = choice
        }
        return best ?: fallback ?: EncoderChoice("", 120, supportsSize = false)
    }

    private fun createEncoder(
        choice: EncoderChoice,
        width: Int,
        height: Int,
        fps: Int,
    ): Pair<MediaCodec, Surface> {
        var lastError: Exception? = null
        // Some encoders reject CBR. Retrying VBR keeps the stream alive
        // instead of leaving camera mode in a reconnect loop.
        for (cbr in listOf(true, false)) {
            val format = MediaFormat.createVideoFormat(
                MediaFormat.MIMETYPE_VIDEO_AVC,
                width,
                height,
            )
            format.setInteger(
                MediaFormat.KEY_COLOR_FORMAT,
                MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface,
            )
            format.setInteger(
                MediaFormat.KEY_BIT_RATE,
                (bitrateMbps * 1_000_000.0).toInt(),
            )
            format.setInteger(MediaFormat.KEY_FRAME_RATE, fps)
            format.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
            if (cbr) {
                try {
                    format.setInteger(
                        MediaFormat.KEY_BITRATE_MODE,
                        MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_CBR,
                    )
                } catch (_: Exception) {
                }
            }
            try {
                format.setInteger(MediaFormat.KEY_OPERATING_RATE, fps)
                format.setInteger(MediaFormat.KEY_LATENCY, 1)
            } catch (_: Exception) {
            }

            val codec = try {
                if (choice.name.isBlank()) {
                    MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
                } else {
                    MediaCodec.createByCodecName(choice.name)
                }
            } catch (exc: Exception) {
                lastError = exc
                continue
            }
            try {
                codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
                val surface = codec.createInputSurface()
                codec.start()
                return codec to surface
            } catch (exc: Exception) {
                lastError = exc
                try {
                    codec.release()
                } catch (_: Exception) {
                }
            }
        }
        throw lastError ?: IllegalStateException("no H.264 encoder is available")
    }

    private fun buildModeAttempts(
        characteristics: CameraCharacteristics,
        map: StreamConfigurationMap,
    ): List<ModeAttempt> {
        val allowHighSpeed = !highSpeedDisabled.get()
        val attempts = mutableListOf<ModeAttempt>()
        for (request in CameraModes.attempts(requestedMode)) {
            val encoder = chooseEncoder(request.width, request.height, request.fps)
            if (!encoder.supportsSize) continue
            val mode = resolveMode(
                characteristics,
                map,
                request,
                encoder.maxFps,
                allowHighSpeed,
            ) ?: continue
            if (attempts.none { sameMode(it.mode, mode) }) {
                attempts.add(ModeAttempt(mode, encoder))
            }
        }
        // Terminal "whatever the camera accepts": the best available mode at
        // or below the requested target, even if it is not on the ladder.
        val terminal = terminalAttempt(characteristics, map, allowHighSpeed)
        if (attempts.none { sameMode(it.mode, terminal.mode) }) {
            attempts.add(terminal)
        }
        return attempts
    }

    private fun sameMode(left: CameraMode, right: CameraMode): Boolean =
        left.size == right.size &&
            left.fps == right.fps &&
            left.highSpeed == right.highSpeed

    private fun resolveMode(
        characteristics: CameraCharacteristics,
        map: StreamConfigurationMap,
        request: CameraModeRequest,
        encoderMaxFps: Int,
        allowHighSpeed: Boolean,
    ): CameraMode? {
        val size = Size(request.width, request.height)
        val targetFps = request.fps.coerceAtLeast(1)
        // Match the desktop's tolerance: a mode within 20% of the requested
        // rate still satisfies that ladder entry.
        val minFps = maxOf(1, (targetFps * 0.8).toInt())
        val encoderFps = encoderMaxFps.coerceAtLeast(1)

        val standardSizes = map.getOutputSizes(SurfaceTexture::class.java)
            ?.toList()
            .orEmpty()
        if (size in standardSizes) {
            val duration = map.getOutputMinFrameDuration(
                SurfaceTexture::class.java,
                size,
            )
            val cameraMax = if (duration > 0L) {
                (1_000_000_000L / duration).toInt().coerceIn(1, 240)
            } else {
                30
            }
            val limit = minOf(cameraMax, encoderFps, targetFps)
            if (limit >= minFps) {
                val ranges = characteristics
                    .get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
                    ?.toList()
                    .orEmpty()
                val range = chooseRangeAtOrBelow(ranges, limit)
                val actual = minOf(limit, range?.upper ?: limit)
                if (actual >= minFps) {
                    return CameraMode(size, actual, range, highSpeed = false)
                }
            }
        }

        if (allowHighSpeed) {
            val highSizes = map.highSpeedVideoSizes?.toList().orEmpty()
            if (size in highSizes) {
                val highLimit = minOf(encoderFps, targetFps)
                val ranges = map.getHighSpeedVideoFpsRangesFor(size)
                    ?.toList()
                    .orEmpty()
                // Prefer a fixed range such as [120, 120] over a variable one
                // such as [30, 120]. Some Camera2 HALs advertise the variable
                // range but reject it with ERROR_CAMERA_DEVICE.
                val usable = ranges.filter {
                    it.upper <= highLimit && it.upper >= minFps
                }
                val range = usable
                    .filter { it.lower == it.upper }
                    .maxByOrNull { it.upper }
                    ?: usable.maxByOrNull { it.upper }
                if (range != null) {
                    return CameraMode(size, range.upper, range, highSpeed = true)
                }
            }
        }
        return null
    }

    private fun terminalAttempt(
        characteristics: CameraCharacteristics,
        map: StreamConfigurationMap,
        allowHighSpeed: Boolean,
    ): ModeAttempt {
        val standardSizes = map.getOutputSizes(SurfaceTexture::class.java)
            ?.toList()
            .orEmpty()
        val candidates = buildList {
            pickSize(
                standardSizes,
                requestedMode.width,
                requestedMode.height,
            )
                ?.takeIf {
                    it.width <= requestedMode.width &&
                        it.height <= requestedMode.height
                }
                ?.let { add(it) }
            standardSizes
                .filter {
                    it.width <= requestedMode.width &&
                        it.height <= requestedMode.height &&
                        it.width >= 640 &&
                        it.height >= 360
                }
                .sortedByDescending { it.width * it.height }
                .forEach { add(it) }
        }.distinct()
        for (size in candidates) {
            val encoderAtSize = chooseEncoder(size.width, size.height, requestedMode.fps)
            if (!encoderAtSize.supportsSize) continue
            val mode = chooseMode(
                characteristics,
                map,
                size.width,
                size.height,
                minOf(encoderAtSize.maxFps, requestedMode.fps),
                allowHighSpeed,
            )
            val encoder = chooseEncoder(
                mode.size.width,
                mode.size.height,
                requestedMode.fps,
            )
            if (!encoder.supportsSize || mode.fps > encoder.maxFps) continue
            return ModeAttempt(mode, encoder)
        }
        // No encoder advertised any candidate size. Keep one best effort
        // attempt so MediaCodec can report a precise error.
        val size = candidates.firstOrNull()
            ?: Size(requestedMode.width, requestedMode.height)
        val encoder = chooseEncoder(size.width, size.height, requestedMode.fps)
        val mode = chooseMode(
            characteristics,
            map,
            size.width,
            size.height,
            minOf(encoder.maxFps, requestedMode.fps),
            allowHighSpeed,
        )
        return ModeAttempt(mode, encoder)
    }

    private fun chooseMode(
        characteristics: CameraCharacteristics,
        map: StreamConfigurationMap,
        targetWidth: Int,
        targetHeight: Int,
        encoderMaxFps: Int,
        allowHighSpeed: Boolean,
    ): CameraMode {
        val standardSizes = map.getOutputSizes(SurfaceTexture::class.java)?.toList()
            .orEmpty()
        val standardSize = pickSize(standardSizes, targetWidth, targetHeight)
        val standardDuration = if (standardSize != null) {
            map.getOutputMinFrameDuration(SurfaceTexture::class.java, standardSize)
        } else {
            0L
        }
        val cameraMax = if (standardDuration > 0L) {
            (1_000_000_000L / standardDuration).toInt().coerceIn(1, 240)
        } else {
            30
        }
        val standardMax = minOf(cameraMax, encoderMaxFps).coerceAtLeast(1)
        val ranges = characteristics
            .get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
            ?.toList()
            .orEmpty()
        val standardRange = chooseStandardRange(ranges, standardMax)
        val standardFps = minOf(
            standardMax,
            standardRange?.upper ?: standardMax,
        ).coerceAtLeast(1)
        var best = CameraMode(
            standardSize ?: Size(targetWidth, targetHeight),
            standardFps,
            standardRange,
            false,
        )

        val highSizes = map.highSpeedVideoSizes?.toList().orEmpty()
        val highSize = highSizes.firstOrNull {
            it.width == targetWidth && it.height == targetHeight
        } ?: pickSize(highSizes, targetWidth, targetHeight)
        if (allowHighSpeed &&
            highSize != null &&
            highSize.width <= targetWidth &&
            highSize.height <= targetHeight
        ) {
            val highRanges = map.getHighSpeedVideoFpsRangesFor(highSize)?.toList()
                .orEmpty()
            // Respect the caller's target cap: a 120 FPS target must not
            // select a variable [120, 240] range and silently double the
            // frame rate and bitrate, while a 240 FPS target may use it.
            val usableHigh = highRanges.filter {
                it.upper <= encoderMaxFps && it.upper >= 60
            }
            val highRange = usableHigh
                .filter { it.lower == it.upper }
                .maxByOrNull { it.upper }
                ?: usableHigh.maxByOrNull { it.upper }
            if (highRange != null && highRange.upper > best.fps) {
                best = CameraMode(highSize, highRange.upper, highRange, true)
            }
        }
        return best
    }

    private fun pickSize(
        sizes: List<Size>,
        targetWidth: Int,
        targetHeight: Int,
    ): Size? {
        if (sizes.isEmpty()) return null
        sizes.firstOrNull { it.width == targetWidth && it.height == targetHeight }
            ?.let { return it }
        val under = sizes.filter {
            it.width <= targetWidth && it.height <= targetHeight &&
                it.width >= 640 && it.height >= 360
        }
        if (under.isNotEmpty()) {
            return under.maxByOrNull { it.width * it.height }
        }
        return sizes.minByOrNull {
            abs(it.width - targetWidth) + abs(it.height - targetHeight)
        }
    }

    private fun chooseRangeAtOrBelow(
        ranges: List<Range<Int>>,
        maxFps: Int,
    ): Range<Int>? {
        return ranges
            .filter { it.upper <= maxFps && it.upper >= 1 }
            .maxWithOrNull(
                compareBy<Range<Int>> { it.upper }.thenBy { it.upper - it.lower },
            )
    }

    private fun chooseStandardRange(
        ranges: List<Range<Int>>,
        maxFps: Int,
    ): Range<Int>? {
        val usable = ranges.filter { it.upper <= maxFps && it.upper >= 15 }
        return usable.maxWithOrNull(
            compareBy<Range<Int>> { it.upper }.thenBy { it.upper - it.lower },
        ) ?: ranges.minByOrNull { abs(it.upper - 30) }
    }

    private fun pipelineCurrent(generation: Long): Boolean =
        running.get() && pipelineGeneration.get() == generation

    private fun createSession(
        device: CameraDevice,
        outputs: List<Surface>,
        mode: CameraMode,
        generation: Long,
    ) {
        val characteristics = (AppContextHolder.context
            .getSystemService(Context.CAMERA_SERVICE) as CameraManager)
            .getCameraCharacteristics(device.id)
        val callback = object : CameraCaptureSession.StateCallback() {
            override fun onConfigured(session: CameraCaptureSession) {
                if (!pipelineCurrent(generation)) {
                    session.close()
                    return
                }
                captureSession = session
                try {
                    startRepeating(device, session, outputs, mode, characteristics)
                    // A working session clears the previous failure so the
                    // same error can be reported again after a recovery.
                    lastError = ""
                } catch (exc: Exception) {
                    failPipeline(mode, "could not start camera: ${exc.message ?: exc}")
                }
            }

            override fun onConfigureFailed(session: CameraCaptureSession) {
                session.close()
                if (!pipelineCurrent(generation)) return
                failPipeline(mode, "camera rejected the capture session")
            }
        }
        if (mode.highSpeed) {
            device.createConstrainedHighSpeedCaptureSession(
                outputs,
                callback,
                cameraHandler,
            )
        } else {
            device.createCaptureSession(outputs, callback, cameraHandler)
        }
    }

    private fun startRepeating(
        device: CameraDevice,
        session: CameraCaptureSession,
        surfaces: List<Surface>,
        mode: CameraMode,
        characteristics: CameraCharacteristics,
    ) {
        val request = device.createCaptureRequest(CameraDevice.TEMPLATE_RECORD)
        surfaces.forEach { request.addTarget(it) }
        request.set(CaptureRequest.CONTROL_MODE, CameraCharacteristics.CONTROL_MODE_AUTO)
        request.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
        request.set(CaptureRequest.CONTROL_AWB_MODE, CaptureRequest.CONTROL_AWB_MODE_AUTO)
        mode.fpsRange?.let {
            request.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, it)
        }
        val afModes = characteristics
            .get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES)
            ?.toSet()
            .orEmpty()
        when {
            CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO in afModes ->
                request.set(
                    CaptureRequest.CONTROL_AF_MODE,
                    CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO,
                )
            CaptureRequest.CONTROL_AF_MODE_AUTO in afModes ->
                request.set(
                    CaptureRequest.CONTROL_AF_MODE,
                    CaptureRequest.CONTROL_AF_MODE_AUTO,
                )
            else ->
                request.set(
                    CaptureRequest.CONTROL_AF_MODE,
                    CaptureRequest.CONTROL_AF_MODE_OFF,
                )
        }
        val stabilization = characteristics
            .get(CameraCharacteristics.CONTROL_AVAILABLE_VIDEO_STABILIZATION_MODES)
            ?.toSet()
            .orEmpty()
        if (CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_OFF in stabilization) {
            request.set(
                CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE,
                CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_OFF,
            )
        }
        val built = request.build()
        if (mode.highSpeed) {
            val highSpeedSession = session as CameraConstrainedHighSpeedCaptureSession
            highSpeedSession.setRepeatingBurst(
                highSpeedSession.createHighSpeedRequestList(built),
                null,
                cameraHandler,
            )
        } else {
            session.setRepeatingRequest(built, null, cameraHandler)
        }
    }

    // ------------------------------------------------------------------
    // Encoding and upload
    // ------------------------------------------------------------------
    private fun startEncoderThread(codec: MediaCodec, generation: Long) {
        val thread = Thread(
            { encodeLoop(codec, generation) },
            "openvrcardboard-camera-encode",
        )
        thread.priority = Thread.NORM_PRIORITY + 1
        encoderThread = thread
        thread.start()
    }

    private fun encodeLoop(codec: MediaCodec, generation: Long) {
        val info = MediaCodec.BufferInfo()
        while (pipelineCurrent(generation) && encoding.get()) {
            try {
                val index = codec.dequeueOutputBuffer(info, 10_000)
                when {
                    index == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                        val format = codec.outputFormat
                        val sps = readCodecBuffer(format.getByteBuffer("csd-0"))
                        val pps = readCodecBuffer(format.getByteBuffer("csd-1"))
                        if (sps.isNotEmpty() || pps.isNotEmpty()) {
                            codecConfig = sps + pps
                        }
                    }
                    index >= 0 -> {
                        if (!pipelineCurrent(generation)) {
                            codec.releaseOutputBuffer(index, false)
                            return
                        }
                        val keyframe =
                            info.flags and MediaCodec.BUFFER_FLAG_KEY_FRAME != 0
                        if (info.size > 0) {
                            val data = ByteArray(info.size)
                            codec.getOutputBuffer(index)?.let { buffer ->
                                buffer.position(info.offset)
                                buffer.limit(info.offset + info.size)
                                buffer.get(data)
                            }
                            if (info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG != 0) {
                                if (data.isNotEmpty()) codecConfig = data
                            } else if (data.isNotEmpty()) {
                                val payload = if (keyframe && codecConfig.isNotEmpty()) {
                                    codecConfig + data
                                } else {
                                    data
                                }
                                enqueueFrame(
                                    payload,
                                    keyframe,
                                    info.presentationTimeUs,
                                    generation,
                                )
                            }
                        }
                        codec.releaseOutputBuffer(index, false)
                    }
                }
            } catch (exc: Exception) {
                if (pipelineCurrent(generation) && encoding.get()) {
                    val message = "encoder failed: ${exc.message ?: exc}"
                    reportError(message)
                    handleDisconnect(message)
                }
                return
            }
        }
    }

    private fun readCodecBuffer(buffer: ByteBuffer?): ByteArray {
        if (buffer == null) return ByteArray(0)
        val copy = buffer.duplicate()
        val bytes = ByteArray(copy.remaining())
        copy.get(bytes)
        return bytes
    }

    private fun enqueueFrame(
        payload: ByteArray,
        keyframe: Boolean,
        ptsUs: Long,
        generation: Long,
    ) {
        val result = synchronized(queueLock) {
            if (!pipelineCurrent(generation) || !encoding.get()) return
            val offered = sendQueue.offer(
                EncodedFrame(payload, keyframe, ptsUs),
                keyframe,
            )
            if (offered == CameraSendQueue.Result.ACCEPTED) {
                queueLock.notifyAll()
            }
            offered
        }
        if (result == CameraSendQueue.Result.OVERFLOW) requestKeyframe()
        if (result == CameraSendQueue.Result.ACCEPTED) {
            encodedFrames.incrementAndGet()
        }
    }

    private fun startSenderThread(generation: Long) {
        val thread = Thread({
            var activeUdp: RtpUdpSender? = null
            var udpFirstSendNs = 0L
            var udpFallback = false
            try {
                while (pipelineCurrent(generation) && encoding.get()) {
                    val frame = synchronized(queueLock) {
                        while (sendQueue.isEmpty &&
                            pipelineCurrent(generation) &&
                            encoding.get()
                        ) {
                            try {
                                queueLock.wait(200)
                            } catch (_: InterruptedException) {
                                Thread.currentThread().interrupt()
                                return@synchronized null
                            }
                        }
                        if (!pipelineCurrent(generation)) null else sendQueue.poll()
                    } ?: continue
                    if (!pipelineCurrent(generation)) break
                    val socket = webSocket ?: continue
                    val queuedBytes = try {
                        socket.queueSize()
                    } catch (_: Exception) {
                        0L
                    }
                    if (queuedBytes > MAX_WEBSOCKET_QUEUE_BYTES) {
                        // OkHttp buffers outgoing WebSocket frames internally. If
                        // that queue backs up, discard to the next keyframe rather
                        // than accumulate latency outside our own send queue.
                        synchronized(queueLock) {
                            sendQueue.dropAfterBackpressure()
                            queueLock.notifyAll()
                        }
                        requestKeyframe()
                        continue
                    }
                    val frameId = sequence
                    val packet = Protocol.cameraPacket(
                        frameId,
                        frame.presentationTimeUs / 1_000_000.0,
                        selectedWidth,
                        selectedHeight,
                        frame.payload,
                        frame.keyframe,
                    )
                    sequence = (sequence + 1) and 0x7FFFFFFF

                    var sentOverUdp = false
                    if (!udpFallback &&
                        rtpAllowed &&
                        cameraTransport == "rtp_udp" &&
                        cameraUdpPort in 1..65535
                    ) {
                        if (activeUdp == null) {
                            activeUdp = createUdpSender(generation)
                            if (activeUdp == null) {
                                udpFallback = true
                                requestKeyframe()
                            } else {
                                udpFirstSendNs = 0L
                            }
                        }
                        val udp = activeUdp
                        if (udp != null) {
                            val nowNs = System.nanoTime()
                            val feedbackTimedOut = udpFirstSendNs != 0L &&
                                nowNs - udpFirstSendNs > RTP_FEEDBACK_TIMEOUT_NS &&
                                !udp.hasRecentFeedback(
                                    nowNs,
                                    RTP_FEEDBACK_TIMEOUT_NS / 1_000_000L,
                                )
                            if (feedbackTimedOut) {
                                Log.w(TAG, "camera RTP feedback timeout; falling back to WebSocket")
                                closeUdpSender()
                                activeUdp = null
                                udpFallback = true
                                requestKeyframe()
                            } else {
                                try {
                                    udp.sendFrame(packet, frameId)
                                    if (udpFirstSendNs == 0L) udpFirstSendNs = nowNs
                                    sentOverUdp = true
                                } catch (exc: Exception) {
                                    Log.w(
                                        TAG,
                                        "camera RTP send failed; falling back to WebSocket: " +
                                            (exc.message ?: exc.javaClass.simpleName),
                                    )
                                    closeUdpSender()
                                    activeUdp = null
                                    udpFallback = true
                                    requestKeyframe()
                                }
                            }
                        }
                    }

                    val sendError = if (sentOverUdp) {
                        null
                    } else {
                        try {
                            if (socket.send(packet.toByteString())) {
                                null
                            } else {
                                "desktop closed the camera stream"
                            }
                        } catch (exc: Exception) {
                            exc.message ?: exc.javaClass.simpleName
                        }
                    }
                    if (sendError == null) {
                        sentFrames.incrementAndGet()
                        statsFrames.incrementAndGet()
                        reportStats(generation)
                    } else {
                        synchronized(queueLock) {
                            sendQueue.clear()
                        }
                        if (pipelineCurrent(generation)) {
                            val message = "camera upload failed: $sendError"
                            reportError(message)
                            handleDisconnect(message)
                        }
                        break
                    }
                }
            } finally {
                if (activeUdp != null) closeUdpSender()
            }
        }, "openvrcardboard-camera-send")
        senderThread = thread
        thread.start()
    }

    private fun createUdpSender(generation: Long): RtpUdpSender? {
        if (!rtpAllowed || cameraTransport != "rtp_udp" || cameraUdpPort !in 1..65535) {
            return null
        }
        return try {
            val endpointHost = DesktopEndpoint.hostPort(host, port).first
            val destination = InetSocketAddress(
                InetAddress.getByName(endpointHost),
                cameraUdpPort,
            )
            val sender = RtpUdpSender(
                destination = destination,
                payloadType = RtpTransport.PAYLOAD_CAMERA,
                token = token,
                fec = true,
                onReport = { report -> applyAdaptiveBitrate(report) },
                onKeyframeRequest = {
                    if (pipelineCurrent(generation)) requestKeyframe()
                },
            )
            if (!sender.start()) {
                sender.close()
                null
            } else {
                udpSender = sender
                sender
            }
        } catch (exc: Exception) {
            Log.w(
                TAG,
                "could not start camera RTP sender: " +
                    (exc.message ?: exc.javaClass.simpleName),
            )
            null
        }
    }

    private fun closeUdpSender() {
        val sender = udpSender
        udpSender = null
        try {
            sender?.close()
        } catch (_: Exception) {
        }
    }

    private fun applyAdaptiveBitrate(report: RtpReport) {
        val requested = (report.targetBitrateKbps / 1000.0)
            .coerceIn(MIN_BITRATE_MBPS, MAX_BITRATE_MBPS)
        val current = bitrateMbps
        if (abs(requested - current) < maxOf(0.25, current * 0.02)) return
        bitrateMbps = requested
        val codec = encoder ?: return
        try {
            val params = Bundle()
            params.putInt(
                MediaCodec.PARAMETER_KEY_VIDEO_BITRATE,
                (requested * 1_000_000.0).toInt(),
            )
            codec.setParameters(params)
        } catch (_: Exception) {
        }
    }

    private fun reportStats(generation: Long) {
        if (!pipelineCurrent(generation)) return
        val now = SystemClock.elapsedRealtime()
        if (statsAt == 0L) statsAt = now
        val elapsed = now - statsAt
        if (elapsed < 1000L) return
        val framesInWindow = statsFrames.getAndSet(0)
        val fps = framesInWindow * 1000.0 / elapsed
        val sent = sentFrames.get()
        val dropped = synchronized(queueLock) { sendQueue.dropped }
        listener.onCameraStatus(
            StatusFormat.cameraStatus(
                selectedWidth,
                selectedHeight,
                selectedFps,
                sensorRotation,
                fps,
                sent,
                dropped,
            ),
        )
        Log.i(
            TAG,
            StatusFormat.cameraLog(
                fps,
                encodedFrames.get(),
                sent,
                dropped,
            ),
        )
        statsAt = now
    }

    private fun requestKeyframe() {
        val codec = encoder ?: return
        try {
            val params = Bundle()
            params.putInt(MediaCodec.PARAMETER_KEY_REQUEST_SYNC_FRAME, 0)
            codec.setParameters(params)
        } catch (_: Exception) {
        }
    }

    private fun beginTeardown() {
        pipelineGeneration.incrementAndGet()
        pipelineStarted.set(false)
        encoding.set(false)
        synchronized(queueLock) {
            sendQueue.reset()
            queueLock.notifyAll()
        }
    }

    /**
     * Invalidate the pipeline immediately (so late camera callbacks close
     * themselves), then close camera/encoder resources on the serial worker.
     */
    private fun requestTeardown(completion: (() -> Unit)? = null) {
        beginTeardown()
        pipelineExecutor.execute {
            finishTeardown()
            completion?.invoke()
        }
    }

    private fun finishTeardown() {
        closeUdpSender()
        val session = captureSession
        captureSession = null
        try {
            session?.stopRepeating()
        } catch (_: Exception) {
        }
        try {
            session?.close()
        } catch (_: Exception) {
        }
        val device = cameraDevice
        cameraDevice = null
        try {
            device?.close()
        } catch (_: Exception) {
        }
        val reader = previewReader
        previewReader = null
        try {
            reader?.setOnImageAvailableListener(null, null)
        } catch (_: Exception) {
        }
        try {
            reader?.close()
        } catch (_: Exception) {
        }
        // Let the encoder thread notice encoding=false and leave dequeue before
        // stopping a codec that is not thread-safe against concurrent calls.
        val currentEncoder = encoderThread
        encoderThread = null
        if (currentEncoder != null && currentEncoder !== Thread.currentThread()) {
            try {
                currentEncoder.join(500)
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
            }
        }
        val codec = encoder
        encoder = null
        try {
            codec?.stop()
        } catch (_: Exception) {
        }
        try {
            codec?.release()
        } catch (_: Exception) {
        }
        try {
            inputSurface?.release()
        } catch (_: Exception) {
        }
        inputSurface = null
        val currentSender = senderThread
        senderThread = null
        if (currentSender != null && currentSender !== Thread.currentThread()) {
            try {
                currentSender.join(500)
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
            }
        }
        val thread = cameraThread
        cameraThread = null
        cameraHandler = null
        if (thread != null && Looper.myLooper() != thread.looper) {
            try {
                thread.quitSafely()
                thread.join(500)
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
            }
        } else {
            thread?.quitSafely()
        }
        codecConfig = ByteArray(0)
    }

    private fun cameraErrorMessage(error: Int): String = when (error) {
        1 -> "camera is in use by another app"
        2 -> "too many cameras are already in use"
        3 -> "camera is disabled by device policy"
        4 -> "camera device reported a fatal error"
        5 -> "camera service is unavailable"
        else -> "camera error $error"
    }

    private fun isFatalCameraError(message: String): Boolean = listOf(
        "permission",
        "no camera",
        "camera disabled",
        "camera is disabled",
        "in use",
    ).any { message.contains(it, ignoreCase = true) }

    private fun failPipeline(mode: CameraMode, message: String) {
        val fatal = isFatalCameraError(message)
        val text = if (mode.highSpeed && !fatal) {
            "$message; trying the next camera mode"
        } else {
            message
        }
        if (!retryNextMode(text, fatal)) {
            pipelineStarted.set(false)
            handleDisconnect(
                text,
                if (fatal) FATAL_RECONNECT_MS else RECONNECT_MS,
            )
        }
    }

    /**
     * Advance to the next resolved camera mode without reconnecting the
     * WebSocket. If every high-speed candidate failed, rebuild the ladder
     * without constrained high-speed sessions and try once more.
     */
    private fun retryNextMode(message: String, fatal: Boolean = isFatalCameraError(message)): Boolean {
        reportError(message)
        if (fatal) return false
        if (modeAttempts.isNotEmpty() && modeAttemptIndex + 1 < modeAttempts.size) {
            modeAttemptIndex += 1
            val next = modeAttempts[modeAttemptIndex].mode
            Log.i(
                TAG,
                "camera fallback: ${next.size.width}×${next.size.height} @ " +
                    "${next.fps} fps (highSpeed=${next.highSpeed})",
            )
            restartPipeline()
            return true
        }
        if (!highSpeedDisabled.get() && modeAttempts.any { it.mode.highSpeed }) {
            highSpeedDisabled.set(true)
            modeAttempts = emptyList()
            modeAttemptIndex = 0
            Log.i(TAG, "camera fallback: retrying without high-speed capture")
            restartPipeline()
            return true
        }
        return false
    }

    private fun restartPipeline() {
        val generation = connectionGeneration.get()
        requestTeardown {
            mainHandler.postDelayed({
                if (running.get() &&
                    connectionGeneration.get() == generation &&
                    !pipelineStarted.get()
                ) {
                    startPipelineIfNeeded()
                }
            }, MODE_RETRY_MS)
        }
    }

    private fun reportError(message: String) {
        val text = message.trim()
        if (text.isEmpty() || text == lastError) return
        lastError = text
        Log.w(TAG, "camera: $text")
        listener.onCameraError(text)
    }
}
