package com.github.yeicor.openvrcardboard

import android.Manifest
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.SharedPreferences
import android.content.pm.PackageInstaller
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Typeface
import android.hardware.display.DisplayManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.provider.Settings
import android.util.Log
import android.view.Display
import android.view.Surface
import android.view.SurfaceHolder
import android.view.View
import android.view.accessibility.AccessibilityManager
import android.view.WindowManager
import android.view.inputmethod.InputMethodManager
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.TextView
import android.widget.Toast
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.ActivityResultLauncher
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.edit
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import com.google.android.material.button.MaterialButtonToggleGroup
import com.google.android.material.materialswitch.MaterialSwitch
import com.google.android.material.textfield.MaterialAutoCompleteTextView
import java.io.File
import java.util.Locale
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.BlockingQueue
import java.util.concurrent.TimeUnit

/**
 * Phone-side driver: streams the rotation vector, gyroscope and accelerometer
 * over UDP while showing the desktop's stereo video stream.
 *
 * The activity is landscape-only and immersive. Settings are kept in shared
 * preferences so a phone can be dedicated to the headset without retyping the
 * desktop address on every launch. Headset mode shows a pure stereo viewer
 * with no Android overlay; tapping the video opens the settings screen, and
 * the hardware back button returns to the viewer or stops the stream.
 */
class MainActivity : AppCompatActivity() {

    companion object {
        private const val TAG = "OpenVRCardboard"
        private const val PREFS = "openvrcardboard"
        private const val KEY_HOST = "host"
        private const val KEY_IMU_PORT = "imu_port"
        private const val KEY_VIDEO_PORT = "video_port"
        private const val KEY_CAMERA_PORT = "camera_port"
        private const val KEY_CAMERA_WIDTH = "camera_width"
        private const val KEY_CAMERA_HEIGHT = "camera_height"
        private const val KEY_CAMERA_FPS = "camera_fps"
        private const val KEY_MODE = "mode"
        private const val KEY_SENSOR_HZ = "sensor_hz"
        private const val KEY_DESKTOP_ID = "desktop_id"
        private const val KEY_DESKTOP_NAME = "desktop_name"
        private const val KEY_LAST_TRANSPORT = "transport"
        private const val KEY_MANUAL_MODE = "manual_mode"
        private const val KEY_CAMERA_FACING = "camera_facing"
        private const val KEY_USE_TCP = "use_tcp"
        private const val KEY_NOTIFICATION_ASKED = "notification_asked"

        private const val MODE_HEADSET = "headset"
        private const val MODE_WEBCAM = "webcam"
        private const val DEFAULT_IMU_PORT = 39101
        private const val DEFAULT_VIDEO_PORT = 8765
        private const val DEFAULT_CAMERA_PORT = 8766
        private const val DEFAULT_SENSOR_HZ = 120
        private const val AUTO_HIDE_RETRY_MS = 1000L
    }

    private fun formatInteger(value: Int): String = String.format(Locale.US, "%d", value)

    private lateinit var hostField: EditText
    private lateinit var imuPortField: EditText
    private lateinit var videoPortField: EditText
    private lateinit var sensorHzField: EditText
    private lateinit var cameraPortField: EditText
    private lateinit var cameraResolutionField: MaterialAutoCompleteTextView
    private lateinit var cameraFpsField: MaterialAutoCompleteTextView
    private lateinit var startButton: Button
    private lateinit var stopButton: Button
    private lateinit var statusText: TextView
    private lateinit var controlsScreen: View
    private lateinit var viewerScreen: View
    private lateinit var returnToViewerButton: View
    private lateinit var panelSubtitle: TextView
    private lateinit var versionBadge: TextView
    private lateinit var updateStatusText: TextView
    private lateinit var updateProgress: ProgressBar
    private lateinit var updateButton: Button
    private lateinit var headsetFields: LinearLayout
    private lateinit var cameraFields: View
    private lateinit var modeGroup: MaterialButtonToggleGroup
    private lateinit var helpText: TextView
    private lateinit var videoView: StereoView
    private lateinit var videoSurface: VideoSurfaceView
    private lateinit var prefs: SharedPreferences
    private lateinit var peerStore: PeerStore
    private lateinit var desktopStatusText: TextView
    private lateinit var stepFind: TextView
    private lateinit var stepPair: TextView
    private lateinit var stepStream: TextView
    private lateinit var manualModeSwitch: MaterialSwitch
    private lateinit var manualFields: LinearLayout
    private lateinit var cameraFacingGroup: MaterialButtonToggleGroup
    private lateinit var cameraPermission: ActivityResultLauncher<String>
    private lateinit var localNetworkPermission: ActivityResultLauncher<String>
    private lateinit var notificationPermission: ActivityResultLauncher<String>
    private lateinit var installPermissionLauncher: ActivityResultLauncher<Intent>
    private lateinit var updateManager: UpdateManager

    private enum class UpdateAction {
        CHECK,
        DOWNLOAD,
        GRANT_PERMISSION,
        RETRY_INSTALL,
        BUSY,
    }

    private var updateAction = UpdateAction.CHECK
    private var currentVersion = "0"
    private var latestRelease: AppUpdate.Release? = null
    private var downloadedApk: File? = null
    private var downloadedVersion = ""
    private var permissionApk: File? = null
    private var permissionVersion = ""
    private var installPendingConfirmation = false

    private val mainHandler = Handler(Looper.getMainLooper())
    private val frameLock = Any()
    private var pendingFrame: DisplayFrame? = null
    private var framePosted = false

    private var displayManager: DisplayManager? = null
    @Volatile
    private var displayRotation = Surface.ROTATION_0
    @Volatile
    private var destroyed = false
    @Volatile
    private var running = false
    private var connecting = false
    @Volatile
    private var connectGeneration = 0
    private var busyStatus: String? = null
    private var connectionError: String? = null
    @Volatile
    private var pairingDialog: AlertDialog? = null
    @Volatile
    private var pairingDecision: BlockingQueue<Boolean>? = null
    @Volatile
    private var pairingAbort: (() -> Unit)? = null
    private var desktopChooserDialog: AlertDialog? = null
    private var activeHost = ""
    private var activeImuPort = DEFAULT_IMU_PORT
    private var activeVideoPort = DEFAULT_VIDEO_PORT
    private var activeCameraPort = DEFAULT_CAMERA_PORT
    private var activeDesktopId = ""
    private var activeUseTcp = false
    private var activeCameraId: String? = null
    private var cameraFacing = CameraCatalogScanner.FACING_BACK
    private var selectedCameraId: String? = null

    private var imuSender: ImuSender? = null
    @Volatile
    private var videoClient: VideoClient? = null
    private var cameraStreamer: CameraStreamer? = null
    private var videoFrames = 0L
    private var displayStatsAt = 0L
    private var displayStatsFrames = 0L
    @Volatile
    private var hardwareActive = false
    private var formatCodec = "jpeg"
    private var formatWidth = 0
    private var formatHeight = 0
    private var formatLayout = Protocol.LAYOUT_MONO

    private data class DisplayFrame(
        val bitmap: Bitmap,
        val layout: Int,
        val release: () -> Unit,
    )

    private var imuStatus = "IMU idle"
    private var videoStatus = "Video idle"
    private var cameraStatus = "Camera idle"
    private var imuBad = false
    private var videoBad = false
    private var cameraBad = false
    private var imuNetworkWarning = ""
    private var videoDropWarning = ""
    private var lastStatusAnnouncement: String? = null
    private var loadingPreferences = false
    private var pendingWebcamStart: (() -> Unit)? = null
    private var pendingLocalNetworkStart: (() -> Unit)? = null
    private var cameraCatalog: CameraCatalog = CameraModes.fallbackCatalog
    private var catalogGeneration = 0
    private var webcamRestartPending = false
    private var webcamRestartToken = 0
    private var pendingAutostart: Runnable? = null
    private lateinit var resolutionAdapter: ArrayAdapter<String>
    private lateinit var fpsAdapter: ArrayAdapter<String>
    private var cameraResolutionIndex = 0
    private var cameraFpsIndex = 0
    private lateinit var imuPortLayout: View
    private lateinit var videoPortLayout: View
    private lateinit var cameraPortLayout: View

    private val stopStreamingReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            if (intent?.action == CameraService.BROADCAST_STOP_STREAMING && running) {
                stopStreaming()
            }
        }
    }

    private val installStatusReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            if (intent?.action != UpdateManager.ACTION_INSTALL_STATUS) return
            val status = intent.getIntExtra(
                PackageInstaller.EXTRA_STATUS,
                PackageInstaller.STATUS_FAILURE,
            )
            val message = intent.getStringExtra(PackageInstaller.EXTRA_STATUS_MESSAGE).orEmpty()
            var openError: String? = null
            if (status == PackageInstaller.STATUS_PENDING_USER_ACTION) {
                val confirm: Intent? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                    intent.getParcelableExtra(Intent.EXTRA_INTENT, Intent::class.java)
                } else {
                    @Suppress("DEPRECATION")
                    intent.getParcelableExtra(Intent.EXTRA_INTENT)
                }
                if (confirm == null) {
                    openError = "system installer did not provide a confirmation screen"
                } else {
                    try {
                        confirm.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                        startActivity(confirm)
                    } catch (error: Exception) {
                        openError =
                            "could not open system installer: ${error.message ?: error}"
                        Log.w(TAG, openError)
                    }
                }
            }
            if (::updateManager.isInitialized) {
                if (openError != null) {
                    updateManager.handleInstallStatus(
                        PackageInstaller.STATUS_FAILURE,
                        openError,
                    )
                } else {
                    updateManager.handleInstallStatus(status, message)
                }
            }
        }
    }

    private val autoHidePanel = Runnable {
        // The webcam screen has no stereo video, so it keeps the controls
        // visible. Headset mode returns to the pure viewer once healthy.
        if (!running || isWebcamMode()) return@Runnable
        // Keep controls visible for accessibility users and while the user is
        // editing fields or the stream is still connecting.
        if (isAccessibilityActive()) return@Runnable
        val bad = imuBad || videoBad
        val summary = "$imuStatus\n$videoStatus"
        // Warnings stay in the status text while the panel is open, but they
        // must not keep the controls over the stereo viewer indefinitely.
        if (bad || isPendingStatus(summary) || controlsScreen.findFocus() != null) {
            scheduleAutoHide(AUTO_HIDE_RETRY_MS)
            return@Runnable
        }
        showViewerIfStreaming()
    }

    private val frameRunnable = Runnable {
        val frame = synchronized(frameLock) {
            val pending = pendingFrame
            pendingFrame = null
            framePosted = false
            pending
        } ?: return@Runnable
        if (destroyed || !running) {
            frame.release()
            return@Runnable
        }
        videoFrames += 1
        noteDisplayedFrame(frame.bitmap.width, frame.bitmap.height, frame.layout)
        videoView.setFrame(frame.bitmap, frame.layout, frame.release)
    }

    private fun noteDisplayedFrame(width: Int, height: Int, layout: Int) {
        displayStatsFrames += 1
        if (displayStatsAt == 0L) displayStatsAt = SystemClock.elapsedRealtime()
        val now = SystemClock.elapsedRealtime()
        val displayElapsed = now - displayStatsAt
        if (displayElapsed >= 2000L) {
            Log.i(
                TAG,
                StatusFormat.displayLog(
                    displayStatsFrames * 1000.0 / displayElapsed,
                    videoFrames,
                    width,
                    height,
                    layout,
                ),
            )
            displayStatsAt = now
            displayStatsFrames = 0
        }
        if (videoFrames == 1L || videoFrames % 30L == 0L) {
            Log.i(
                TAG,
                "displayed $videoFrames video frames ${width}x$height layout=$layout",
            )
        }
    }

    private val displayListener = object : DisplayManager.DisplayListener {
        override fun onDisplayAdded(displayId: Int) = Unit

        override fun onDisplayRemoved(displayId: Int) = Unit

        override fun onDisplayChanged(displayId: Int) {
            val display = resolveDisplay() ?: return
            if (displayId == display.displayId) {
                displayRotation = display.rotation
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        AppContextHolder.install(this)
        WindowCompat.setDecorFitsSystemWindows(window, false)
        setContentView(R.layout.activity_main)

        prefs = getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        peerStore = PeerStore(prefs)
        cameraPermission = registerForActivityResult(
            ActivityResultContracts.RequestPermission(),
        ) { granted ->
            val pending = pendingWebcamStart
            pendingWebcamStart = null
            if (granted) {
                if (pending != null) {
                    pending.invoke()
                } else {
                    busyStatus = null
                    startButton.isEnabled = true
                    updateStatus()
                }
            } else {
                running = false
                busyStatus = null
                cameraBad = true
                cameraStatus =
                    "Camera permission denied — allow Camera in Android Settings " +
                        "to use Camera mode."
                startButton.isEnabled = true
                stopButton.isEnabled = false
                showControls()
                updateStatus()
                toast("Camera permission is required for Camera mode")
                showPermissionSettingsDialog(
                    getString(R.string.camera_permission_title),
                    getString(R.string.camera_permission_denied),
                )
            }
        }
        notificationPermission = registerForActivityResult(
            ActivityResultContracts.RequestPermission(),
        ) { granted ->
            Log.i(
                TAG,
                if (granted) {
                    "notification permission granted"
                } else {
                    "notification permission denied; camera status stays in the app"
                },
            )
        }
        localNetworkPermission = registerForActivityResult(
            ActivityResultContracts.RequestPermission(),
        ) { granted ->
            val pending = pendingLocalNetworkStart
            pendingLocalNetworkStart = null
            if (granted) {
                if (pending != null) {
                    pending.invoke()
                } else {
                    busyStatus = null
                    startButton.isEnabled = true
                    updateStatus()
                }
            } else {
                showLocalNetworkDenied()
            }
        }
        installPermissionLauncher = registerForActivityResult(
            ActivityResultContracts.StartActivityForResult(),
        ) {
            resolvePendingInstallPermission()
        }
        bindViews()
        ContextCompat.registerReceiver(
            this,
            stopStreamingReceiver,
            IntentFilter(CameraService.BROADCAST_STOP_STREAMING),
            ContextCompat.RECEIVER_NOT_EXPORTED,
        )
        ContextCompat.registerReceiver(
            this,
            installStatusReceiver,
            IntentFilter(UpdateManager.ACTION_INSTALL_STATUS),
            ContextCompat.RECEIVER_NOT_EXPORTED,
        )
        setupCameraSelectors()
        loadPreferences()
        manualModeSwitch.setOnCheckedChangeListener { _, checked ->
            if (loadingPreferences) return@setOnCheckedChangeListener
            prefs.edit { putBoolean(KEY_MANUAL_MODE, checked) }
            updateModeVisibility()
            updateDesktopStatusText()
        }
        applyIntentOverrides()
        updateKeepScreenOn()
        enterImmersiveMode()

        displayManager = getSystemService(DisplayManager::class.java)
        displayRotation = resolveDisplay()?.rotation ?: Surface.ROTATION_0
        applyPreferredRefreshRate()

        startButton.setOnClickListener { startStreaming() }
        stopButton.setOnClickListener { stopStreaming() }
        viewerScreen.setOnClickListener {
            if (running) {
                mainHandler.removeCallbacks(autoHidePanel)
                showControls()
            }
        }
        returnToViewerButton.setOnClickListener { showViewerIfStreaming() }
        updateButton.setOnClickListener { onUpdateButtonClicked() }
        updateManager = UpdateManager(this) { event -> handleUpdateEvent(event) }
        currentVersion = updateManager.currentVersionName()
        versionBadge.text = getString(R.string.version_badge, currentVersion)
        setUpdateStatus(getString(R.string.update_version, currentVersion))
        updateManager.check(currentVersion, manual = false)
        modeGroup.addOnButtonCheckedListener { _, _, isChecked ->
            if (!isChecked) return@addOnButtonCheckedListener
            if (!loadingPreferences) {
                pendingWebcamStart = null
                pendingLocalNetworkStart = null
            }
            updateModeVisibility()
            updateKeepScreenOn()
            if (!loadingPreferences && (running || connecting)) {
                stopStreaming()
            } else {
                updateStatus()
            }
        }

        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                if (running) {
                    if (!isWebcamMode() && !isViewerVisible()) {
                        showViewerIfStreaming()
                    } else {
                        stopStreaming()
                    }
                } else {
                    isEnabled = false
                    onBackPressedDispatcher.onBackPressed()
                }
            }
        })

        updateStatus()
    }

    private fun hasStreamingIntentOverrides(intent: Intent): Boolean = listOf(
        "manual",
        "host",
        "imu_port",
        "video_port",
        "camera_port",
        "camera_facing",
        "camera_id",
        "camera_width",
        "camera_height",
        "camera_fps",
        "mode",
        "sensor_hz",
    ).any { intent.hasExtra(it) }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        if (hasStreamingIntentOverrides(intent) && (running || connecting)) {
            // Show the panel if this intent does not auto-start a new stream
            // (and briefly while auto-start validates); otherwise a new
            // intent arriving while the controls were auto-hidden would
            // leave the screen blank with no way back to Start.
            stopStreaming(showPanel = true)
        }
        applyIntentOverrides()
    }

    private fun cancelPendingAutostart() {
        pendingAutostart?.let { mainHandler.removeCallbacks(it) }
        pendingAutostart = null
    }

    private fun applyIntentOverrides() {
        cancelPendingAutostart()
        val intent = intent ?: return
        var changed = false
        if (intent.hasExtra("manual")) {
            manualModeSwitch.isChecked = intent.getBooleanExtra("manual", false)
            changed = true
        }
        if (intent.hasExtra("host")) {
            hostField.setText(intent.getStringExtra("host") ?: "")
            if (!intent.hasExtra("manual")) manualModeSwitch.isChecked = true
            changed = true
        }
        if (intent.hasExtra("imu_port")) {
            imuPortField.setText(formatInteger(intent.getIntExtra("imu_port", DEFAULT_IMU_PORT)))
            changed = true
        }
        if (intent.hasExtra("video_port")) {
            videoPortField.setText(formatInteger(intent.getIntExtra("video_port", DEFAULT_VIDEO_PORT)))
            changed = true
        }
        if (intent.hasExtra("camera_port")) {
            cameraPortField.setText(
                formatInteger(intent.getIntExtra("camera_port", DEFAULT_CAMERA_PORT)),
            )
            changed = true
        }
        if (intent.hasExtra("camera_facing") || intent.hasExtra("camera_id")) {
            val requestedFacing = when {
                intent.hasExtra("camera_facing") -> {
                    val value = intent.getStringExtra("camera_facing")?.trim()?.lowercase()
                    if (value == CameraCatalogScanner.FACING_FRONT ||
                        value == "facing_front"
                    ) {
                        CameraCatalogScanner.FACING_FRONT
                    } else {
                        CameraCatalogScanner.FACING_BACK
                    }
                }
                else -> {
                    val cameraId = intent.getStringExtra("camera_id").orEmpty()
                    CameraCatalogScanner.facingForCamera(this, cameraId)
                        ?: CameraCatalogScanner.FACING_BACK
                }
            }
            if (setCameraFacing(requestedFacing, persist = true, restartActive = false)) {
                changed = true
            }
        }
        if (intent.hasExtra("camera_width") ||
            intent.hasExtra("camera_height") ||
            intent.hasExtra("camera_fps")
        ) {
            val current = selectedCameraMode()
            val width = if (intent.hasExtra("camera_width")) {
                intent.getIntExtra("camera_width", current.width)
            } else {
                current.width
            }
            val height = if (intent.hasExtra("camera_height")) {
                intent.getIntExtra("camera_height", current.height)
            } else {
                current.height
            }
            val fps = if (intent.hasExtra("camera_fps")) {
                intent.getIntExtra("camera_fps", current.fps)
            } else {
                current.fps
            }
            selectCameraMode(
                cameraCatalog.selectionOrDefault(width, height, fps),
            )
            changed = true
        }
        if (intent.hasExtra("mode")) {
            val mode = intent.getStringExtra("mode") ?: MODE_HEADSET
            if (mode.equals(MODE_WEBCAM, ignoreCase = true)) {
                modeGroup.check(R.id.webcamModeButton)
            } else {
                modeGroup.check(R.id.headsetModeButton)
            }
            updateModeVisibility()
            changed = true
        }
        if (intent.hasExtra("sensor_hz")) {
            sensorHzField.setText(formatInteger(intent.getIntExtra("sensor_hz", DEFAULT_SENSOR_HZ)))
            changed = true
        }
        updateModeVisibility()
        updateDesktopStatusText()
        if (changed) {
            val imuPort = imuPortField.text.toString().toIntOrNull() ?: DEFAULT_IMU_PORT
            val videoPort = videoPortField.text.toString().toIntOrNull() ?: DEFAULT_VIDEO_PORT
            val cameraPort = cameraPortField.text.toString().toIntOrNull() ?: DEFAULT_CAMERA_PORT
            val sensorHz = sensorHzField.text.toString().toIntOrNull() ?: DEFAULT_SENSOR_HZ
            savePreferences(
                hostField.text.toString().trim(),
                imuPort,
                videoPort,
                cameraPort,
                sensorHz,
                if (isWebcamMode()) MODE_WEBCAM else MODE_HEADSET,
            )
        }
        if (intent.getBooleanExtra("autostart", false)) {
            val runnable = Runnable {
                pendingAutostart = null
                if (!destroyed && !isFinishing) startStreaming()
            }
            pendingAutostart = runnable
            mainHandler.postDelayed(runnable, 600)
        }
    }

    private fun bindViews() {
        hostField = findViewById(R.id.hostField)
        imuPortField = findViewById(R.id.imuPortField)
        videoPortField = findViewById(R.id.videoPortField)
        imuPortLayout = findViewById(R.id.imuPortLayout)
        videoPortLayout = findViewById(R.id.videoPortLayout)
        cameraPortLayout = findViewById(R.id.cameraPortLayout)
        sensorHzField = findViewById(R.id.sensorHzField)
        cameraPortField = findViewById(R.id.cameraPortField)
        cameraResolutionField = findViewById(R.id.cameraResolutionField)
        cameraFpsField = findViewById(R.id.cameraFpsField)
        startButton = findViewById(R.id.startButton)
        stopButton = findViewById(R.id.stopButton)
        statusText = findViewById(R.id.statusText)
        desktopStatusText = findViewById(R.id.desktopStatusText)
        stepFind = findViewById(R.id.stepFind)
        stepPair = findViewById(R.id.stepPair)
        stepStream = findViewById(R.id.stepStream)
        manualModeSwitch = findViewById(R.id.manualModeSwitch)
        manualFields = findViewById(R.id.manualFields)
        cameraFacingGroup = findViewById(R.id.cameraFacingGroup)
        controlsScreen = findViewById(R.id.controlsScreen)
        viewerScreen = findViewById(R.id.viewerScreen)
        returnToViewerButton = findViewById(R.id.returnToViewerButton)
        panelSubtitle = findViewById(R.id.panelSubtitle)
        versionBadge = findViewById(R.id.versionBadge)
        updateStatusText = findViewById(R.id.updateStatusText)
        updateProgress = findViewById(R.id.updateProgress)
        updateButton = findViewById(R.id.updateButton)
        headsetFields = findViewById(R.id.headsetFields)
        cameraFields = findViewById(R.id.cameraFields)
        modeGroup = findViewById(R.id.modeGroup)
        helpText = findViewById(R.id.helpText)
        videoView = findViewById(R.id.videoView)
        videoSurface = findViewById(R.id.videoSurface)
        videoSurface.holder.addCallback(object : SurfaceHolder.Callback {
            override fun surfaceCreated(holder: SurfaceHolder) {
                if (running && hardwareActive) {
                    videoClient?.setSurface(holder.surface)
                }
            }

            override fun surfaceChanged(
                holder: SurfaceHolder,
                format: Int,
                width: Int,
                height: Int,
            ) = Unit

            override fun surfaceDestroyed(holder: SurfaceHolder) {
                videoClient?.setSurface(null)
            }
        })
    }

    private fun loadPreferences() {
        loadingPreferences = true
        hostField.setText(prefs.getString(KEY_HOST, ""))
        imuPortField.setText(formatInteger(prefs.getInt(KEY_IMU_PORT, DEFAULT_IMU_PORT)))
        videoPortField.setText(formatInteger(prefs.getInt(KEY_VIDEO_PORT, DEFAULT_VIDEO_PORT)))
        cameraPortField.setText(
            formatInteger(prefs.getInt(KEY_CAMERA_PORT, DEFAULT_CAMERA_PORT)),
        )
        sensorHzField.setText(formatInteger(prefs.getInt(KEY_SENSOR_HZ, DEFAULT_SENSOR_HZ)))
        manualModeSwitch.isChecked = prefs.getBoolean(KEY_MANUAL_MODE, false)
        if (prefs.getString(KEY_MODE, MODE_HEADSET) == MODE_WEBCAM) {
            modeGroup.check(R.id.webcamModeButton)
        } else {
            modeGroup.check(R.id.headsetModeButton)
        }
        loadingPreferences = false
        updateModeVisibility()
        updateDesktopStatusText()
        stopButton.isEnabled = false
    }

    private fun cameraPrefKey(base: String, facing: String): String =
        if (facing == CameraCatalogScanner.FACING_FRONT) "${base}_front" else base

    private fun resolveCameraId(facing: String): String? =
        CameraCatalogScanner.cameraIdFor(this, facing)

    private fun setupCameraSelectors() {
        resolutionAdapter = ArrayAdapter(
            this,
            android.R.layout.simple_list_item_1,
            mutableListOf<String>(),
        )
        cameraResolutionField.setAdapter(resolutionAdapter)
        cameraResolutionField.setOnClickListener { cameraResolutionField.showDropDown() }
        fpsAdapter = ArrayAdapter(
            this,
            android.R.layout.simple_list_item_1,
            mutableListOf<String>(),
        )
        cameraFpsField.setAdapter(fpsAdapter)
        cameraFpsField.setOnClickListener { cameraFpsField.showDropDown() }

        cameraResolutionField.setOnItemClickListener { _, _, position, _ ->
            val resolution = cameraCatalog.resolutions.getOrNull(position)
                ?: return@setOnItemClickListener
            val currentFps = selectedCameraMode().fps
            cameraResolutionIndex = position
            updateFpsOptions(resolution, preferredFps = currentFps)
            onCameraSelectionChanged()
        }
        cameraFpsField.setOnItemClickListener { _, _, position, _ ->
            val rates = selectedResolution().frameRates
            cameraFpsIndex = position.coerceIn(rates.indices)
            onCameraSelectionChanged()
        }

        val savedFacing = prefs.getString(KEY_CAMERA_FACING, CameraCatalogScanner.FACING_BACK)
        val requested = if (savedFacing == CameraCatalogScanner.FACING_FRONT) {
            CameraCatalogScanner.FACING_FRONT
        } else {
            CameraCatalogScanner.FACING_BACK
        }
        val initialFacing = if (requested == CameraCatalogScanner.FACING_FRONT &&
            resolveCameraId(requested) == null
        ) {
            CameraCatalogScanner.FACING_BACK
        } else {
            requested
        }
        cameraFacing = initialFacing
        selectedCameraId = resolveCameraId(initialFacing)
        cameraFacingGroup.check(
            if (cameraFacing == CameraCatalogScanner.FACING_FRONT) {
                R.id.frontCameraButton
            } else {
                R.id.rearCameraButton
            },
        )
        cameraFacingGroup.addOnButtonCheckedListener { _, buttonId, isChecked ->
            if (!isChecked || loadingPreferences) return@addOnButtonCheckedListener
            val facing = if (buttonId == R.id.frontCameraButton) {
                CameraCatalogScanner.FACING_FRONT
            } else {
                CameraCatalogScanner.FACING_BACK
            }
            if (facing == cameraFacing) return@addOnButtonCheckedListener
            if (!setCameraFacing(facing, persist = true, restartActive = running && isWebcamMode())) {
                toast("Front camera is not available")
                cameraFacingGroup.check(
                    if (cameraFacing == CameraCatalogScanner.FACING_FRONT) {
                        R.id.frontCameraButton
                    } else {
                        R.id.rearCameraButton
                    },
                )
            }
        }
        loadCameraCatalogForFacing(cameraFacing, restorePrefs = true)
    }

    private fun setCameraFacing(
        facing: String,
        persist: Boolean,
        restartActive: Boolean,
    ): Boolean {
        val normalized = if (facing == CameraCatalogScanner.FACING_FRONT) {
            CameraCatalogScanner.FACING_FRONT
        } else {
            CameraCatalogScanner.FACING_BACK
        }
        val id = resolveCameraId(normalized) ?: return false
        val changed = normalized != cameraFacing
        cameraFacing = normalized
        selectedCameraId = id
        if (persist) {
            prefs.edit { putString(KEY_CAMERA_FACING, normalized) }
        }
        val targetButton = if (normalized == CameraCatalogScanner.FACING_FRONT) {
            R.id.frontCameraButton
        } else {
            R.id.rearCameraButton
        }
        if (cameraFacingGroup.checkedButtonId != targetButton) {
            cameraFacingGroup.check(targetButton)
        }
        loadCameraCatalogForFacing(normalized, restorePrefs = true)
        if (restartActive && changed) restartActiveWebcam()
        return true
    }

    private fun loadCameraCatalogForFacing(facing: String, restorePrefs: Boolean) {
        val id = resolveCameraId(facing) ?: selectedCameraId ?: return
        selectedCameraId = id
        val generation = ++catalogGeneration
        val cached = CameraCatalogScanner.cached(id)
        if (cached != null) {
            applyCameraCatalog(facing, id, cached, restorePrefs)
            return
        }
        // Show the shared fallback catalog immediately and scan hardware
        // capabilities off the UI thread. The cached result replaces the
        // fallback as soon as it is ready.
        applyCameraCatalog(facing, id, CameraModes.fallbackCatalog, restorePrefs)
        val appContext = applicationContext
        Thread({
            val scanned = CameraCatalogScanner.scan(appContext, id)
            mainHandler.post {
                if (destroyed || generation != catalogGeneration) return@post
                if (selectedCameraId != id) return@post
                applyCameraCatalog(facing, id, scanned, restorePrefs)
            }
        }, "openvrcardboard-camera-catalog").apply { isDaemon = true }.start()
    }

    private fun applyCameraCatalog(
        facing: String,
        id: String,
        catalog: CameraCatalog,
        restorePrefs: Boolean,
    ) {
        cameraCatalog = catalog
        resolutionAdapter.clear()
        resolutionAdapter.addAll(cameraCatalog.resolutions.map { it.label })
        resolutionAdapter.notifyDataSetChanged()
        val width = if (restorePrefs) {
            prefs.getInt(cameraPrefKey(KEY_CAMERA_WIDTH, facing), -1)
        } else {
            -1
        }
        val height = if (restorePrefs) {
            prefs.getInt(cameraPrefKey(KEY_CAMERA_HEIGHT, facing), -1)
        } else {
            -1
        }
        val fps = if (restorePrefs) {
            prefs.getInt(cameraPrefKey(KEY_CAMERA_FPS, facing), -1)
        } else {
            -1
        }
        val mode = if (width > 0 && height > 0 && fps > 0) {
            cameraCatalog.selectionOrDefault(width, height, fps)
        } else {
            cameraCatalog.defaultMode
        }
        selectCameraMode(mode)
        Log.i(
            TAG,
            "camera $facing ($id) options: " +
                cameraCatalog.resolutions.joinToString("; ") { resolution ->
                    "${resolution.label}@" + resolution.frameRates.joinToString("/")
                },
        )
    }

    private fun onCameraSelectionChanged() {
        saveCameraSelection()
        if (running && isWebcamMode()) restartActiveWebcam()
    }

    private fun restartActiveWebcam() {
        if (!isWebcamMode() || activeHost.isBlank()) return
        if (!running) {
            // A previous restart is already tearing down; its completion
            // reads the latest selection, so coalesce rapid changes.
            return
        }
        webcamRestartPending = true
        webcamRestartToken += 1
        val token = webcamRestartToken
        // Wait for the previous camera/encoder teardown before opening the
        // new mode so rapid resolution/facing changes cannot hit
        // ERROR_CAMERA_IN_USE, without blocking the UI thread.
        stopStreaming(showPanel = false) {
            mainHandler.post {
                if (destroyed || token != webcamRestartToken) return@post
                webcamRestartPending = false
                if (!running && !connecting && isWebcamMode() && activeHost.isNotBlank()) {
                    val token = peerStore.tokenFor(activeDesktopId)
                    if (token.isEmpty()) {
                        connectionError = DesktopControl.PAIRING_EXPIRED_MESSAGE
                        startButton.isEnabled = true
                        stopButton.isEnabled = false
                        showControls()
                        updateStatus()
                        return@post
                    }
                    startWebcam(
                        activeHost,
                        activeCameraPort,
                        token,
                        selectedCameraMode(),
                        selectedCameraId,
                    )
                }
            }
        }
    }

    private fun selectedResolution(): CameraResolutionOption =
        cameraCatalog.resolutions.getOrElse(cameraResolutionIndex) {
            cameraCatalog.defaultResolution
        }

    private fun updateFpsOptions(
        resolution: CameraResolutionOption,
        preferredFps: Int? = null,
    ) {
        val rates = resolution.frameRates
        if (rates.isEmpty()) return
        val preferredIndex = preferredFps?.let { rates.indexOf(it) } ?: -1
        cameraFpsIndex = if (preferredIndex >= 0) preferredIndex else 0
        fpsAdapter.clear()
        fpsAdapter.addAll(rates.map { CameraModes.fpsLabel(it) })
        fpsAdapter.notifyDataSetChanged()
        cameraFpsField.setText(
            CameraModes.fpsLabel(rates[cameraFpsIndex]),
            false,
        )
    }

    private fun selectCameraMode(mode: CameraModeRequest) {
        val normalized = cameraCatalog.selectionOrDefault(mode.width, mode.height, mode.fps)
        val selected = cameraCatalog.resolutions.indexOfFirst {
            it.width == normalized.width && it.height == normalized.height
        }.coerceAtLeast(0)
        cameraResolutionIndex = selected
        val resolution = cameraCatalog.resolutions.getOrElse(selected) {
            cameraCatalog.defaultResolution
        }
        cameraResolutionField.setText(resolution.label, false)
        updateFpsOptions(resolution, preferredFps = normalized.fps)
    }

    private fun selectedCameraMode(): CameraModeRequest {
        val resolution = selectedResolution()
        val fps = resolution.frameRates.getOrElse(cameraFpsIndex) {
            resolution.frameRates.firstOrNull() ?: CameraModes.DEFAULT_FPS
        }
        return resolution.mode(fps)
    }

    private fun saveCameraSelection() {
        val mode = selectedCameraMode()
        prefs.edit {
            putInt(cameraPrefKey(KEY_CAMERA_WIDTH, cameraFacing), mode.width)
            putInt(cameraPrefKey(KEY_CAMERA_HEIGHT, cameraFacing), mode.height)
            putInt(cameraPrefKey(KEY_CAMERA_FPS, cameraFacing), mode.fps)
            putString(KEY_CAMERA_FACING, cameraFacing)
        }
    }

    private fun isWebcamMode(): Boolean =
        modeGroup.checkedButtonId == R.id.webcamModeButton

    private fun savePreferences(
        host: String,
        imuPort: Int,
        videoPort: Int,
        cameraPort: Int,
        sensorHz: Int,
        mode: String,
    ) {
        prefs.edit {
            putString(KEY_HOST, host)
            putInt(KEY_IMU_PORT, imuPort)
            putInt(KEY_VIDEO_PORT, videoPort)
            putInt(KEY_CAMERA_PORT, cameraPort)
            putInt(KEY_SENSOR_HZ, sensorHz)
            putString(KEY_MODE, mode)
            putString(KEY_CAMERA_FACING, cameraFacing)
        }
        saveCameraSelection()
    }

    private fun updateModeVisibility() {
        val webcam = isWebcamMode()
        val manual = manualModeSwitch.isChecked
        manualFields.visibility = if (manual) View.VISIBLE else View.GONE
        imuPortLayout.visibility = if (webcam) View.GONE else View.VISIBLE
        videoPortLayout.visibility = if (webcam) View.GONE else View.VISIBLE
        cameraPortLayout.visibility = if (webcam) View.VISIBLE else View.GONE
        headsetFields.visibility = if (webcam) View.GONE else View.VISIBLE
        cameraFields.visibility = if (webcam) View.VISIBLE else View.GONE
        panelSubtitle.setText(
            if (webcam) R.string.panel_subtitle_webcam else R.string.panel_subtitle_headset,
        )
        if (!webcam) {
            // The camera port is hidden in headset mode. Do not let an invalid
            // value typed in camera mode block a headset start.
            val text = cameraPortField.text.toString().trim()
            if (text.isNotEmpty() && (text.toIntOrNull() ?: 0) !in 1..65535) {
                cameraPortField.setText(
                    formatInteger(prefs.getInt(KEY_CAMERA_PORT, DEFAULT_CAMERA_PORT)),
                )
            }
        }
        if (webcam || !manual) {
            // Sensor Hz only applies to a manual headset connection. When the
            // field is hidden, never let a stale/invalid value block Start.
            val text = sensorHzField.text.toString().trim()
            if (text.isNotEmpty() && (text.toIntOrNull() ?: 0) !in 10..400) {
                sensorHzField.setText(
                    formatInteger(
                        prefs.getInt(KEY_SENSOR_HZ, DEFAULT_SENSOR_HZ).coerceIn(10, 400),
                    ),
                )
            }
        }
        helpText.setText(if (webcam) R.string.help_webcam else R.string.help)
    }

    // ------------------------------------------------------------------
    // Streaming lifecycle
    // ------------------------------------------------------------------
    private fun hasLocalNetworkPermission(): Boolean {
        // Android 17 (API 37) blocks LAN sockets unless this runtime
        // permission is granted. Earlier releases only need INTERNET.
        return Build.VERSION.SDK_INT < 37 ||
            ContextCompat.checkSelfPermission(
                this,
                Manifest.permission.ACCESS_LOCAL_NETWORK,
            ) == PackageManager.PERMISSION_GRANTED
    }

    private fun withLocalNetworkPermission(action: () -> Unit) {
        if (hasLocalNetworkPermission()) {
            action()
            return
        }
        pendingLocalNetworkStart = action
        startButton.isEnabled = false
        busyStatus = "Waiting for nearby devices permission…"
        showControls()
        if (isWebcamMode()) {
            cameraBad = false
            cameraStatus = "Waiting for nearby devices permission…"
        } else {
            imuBad = false
            videoBad = false
            imuStatus = "Waiting for nearby devices permission…"
            videoStatus = "Waiting for nearby devices permission…"
        }
        updateStatus()
        localNetworkPermission.launch(Manifest.permission.ACCESS_LOCAL_NETWORK)
    }

    private fun showLocalNetworkDenied() {
        running = false
        busyStatus = null
        startButton.isEnabled = true
        stopButton.isEnabled = false
        showControls()
        val denied = "Nearby devices permission denied — allow it in Android " +
            "Settings to reach the desktop."
        if (isWebcamMode()) {
            cameraBad = true
            cameraStatus = denied
        } else {
            imuBad = true
            videoBad = true
            imuStatus = denied
            videoStatus = denied
        }
        updateStatus()
        toast("Allow Nearby devices so the phone can connect to the desktop")
        if (!destroyed && !isFinishing) {
            showPermissionSettingsDialog(
                getString(R.string.local_network_permission_title),
                getString(R.string.local_network_permission_denied),
            )
        }
    }

    private fun showPermissionSettingsDialog(title: String, message: String) {
        if (destroyed || isFinishing) return
        AlertDialog.Builder(this)
            .setTitle(title)
            .setMessage(message)
            .setPositiveButton(R.string.open_settings) { _, _ -> openAppSettings() }
            .setNegativeButton(R.string.cancel, null)
            .show()
    }

    private fun openAppSettings() {
        try {
            startActivity(
                Intent(
                    Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                    Uri.fromParts("package", packageName, null),
                ),
            )
        } catch (error: Exception) {
            Log.w(TAG, "could not open app settings: ${error.message ?: error}")
        }
    }

    private fun isLoopbackHost(host: String): Boolean =
        DesktopEndpoint.isLoopback(host)

    private fun updateDesktopStatusText() {
        if (!::desktopStatusText.isInitialized) return
        val manual = manualModeSwitch.isChecked
        val host = hostField.text.toString().trim()
        val savedName = prefs.getString(KEY_DESKTOP_NAME, "").orEmpty().trim()
        val message: String
        val color: Int
        when {
            connectionError != null && !connecting && !running -> {
                message = "${connectionError}\nTap Start to try again, or open " +
                    "Advanced connection below."
                color = R.color.status_error
            }
            connecting || (busyStatus != null && !running) -> {
                message = busyStatus ?: "Searching for your desktop…"
                color = R.color.status_warning
            }
            running -> {
                val target = when {
                    manual && host.isNotEmpty() -> host
                    savedName.isNotEmpty() -> savedName
                    host.isNotEmpty() -> host
                    else -> "desktop"
                }
                message = "Connection active: $target — tap the video to hide or " +
                    "show these controls."
                color = R.color.status_good
            }
            manual -> {
                if (host.isEmpty()) {
                    message = "Manual connection: enter the desktop address and " +
                        "ports below."
                    color = R.color.status_warning
                } else {
                    message = "Manual connection to $host — tap Start to connect."
                    color = R.color.on_surface_variant
                }
            }
            else -> {
                if (savedName.isNotEmpty() || host.isNotEmpty()) {
                    val label = savedName.ifEmpty { host }
                    val storedTransport = prefs.getString(KEY_LAST_TRANSPORT, "").orEmpty()
                    val transport = if (host.isNotEmpty()) {
                        DesktopDiscovery.effectiveTransport(host, storedTransport)
                    } else {
                        storedTransport
                    }
                    val route = DesktopDiscovery.transportLabel(transport)
                    val suffix = if (route.isNotEmpty()) " ($route)" else ""
                    message = "Desktop: $label$suffix — tap Start to connect " +
                        "automatically."
                } else {
                    message = getString(R.string.desktop_searching_hint)
                }
                color = R.color.on_surface_variant
            }
        }
        setTextIfChanged(desktopStatusText, message)
        desktopStatusText.setTextColor(getColor(color))
        updateConnectionSteps()
    }

    private fun updateConnectionSteps() {
        if (!::stepFind.isInitialized) return
        val savedId = prefs.getString(KEY_DESKTOP_ID, "").orEmpty()
        val host = hostField.text.toString().trim()
        val tokenDesktopId = activeDesktopId.ifEmpty { savedId }
        val hasSavedDesktop = savedId.isNotEmpty() || host.isNotEmpty()
        val hasSavedToken = tokenDesktopId.isNotEmpty() &&
            peerStore.tokenFor(tokenDesktopId).isNotEmpty()
        val current = ConnectionGuide.currentStep(
            running = running,
            connecting = connecting,
            pairing = pairingDialog != null,
            hasSavedDesktop = hasSavedDesktop,
            hasSavedToken = hasSavedToken,
            errorText = connectionError,
            busyText = busyStatus,
        )
        val steps = listOf(
            stepFind to ConnectionStep.FIND_DESKTOP,
            stepPair to ConnectionStep.PAIR,
            stepStream to ConnectionStep.STREAM,
        )
        for ((view, step) in steps) {
            val done = step.ordinal < current.ordinal
            val active = step == current
            view.setTextColor(
                getColor(
                    when {
                        active -> R.color.accent
                        done -> R.color.status_good
                        else -> R.color.on_surface_variant
                    },
                ),
            )
            view.alpha = if (active || done) 1f else 0.6f
            view.setTypeface(null, if (active) Typeface.BOLD else Typeface.NORMAL)
        }
    }

    private fun activeWarningText(): String =
        listOf(imuNetworkWarning, videoDropWarning)
            .filter { it.isNotBlank() }
            .joinToString("\n")

    private fun startStreaming() {
        cancelPendingAutostart()
        if (running || connecting) return
        val webcam = isWebcamMode()
        val manual = manualModeSwitch.isChecked
        val mode = if (webcam) MODE_WEBCAM else MODE_HEADSET
        // The sensor rate field is hidden in Camera mode and in automatic
        // connection mode. Never let a stale hidden value block Start.
        val sensorHz = if (webcam || !manual) {
            prefs.getInt(KEY_SENSOR_HZ, DEFAULT_SENSOR_HZ).coerceIn(10, 400)
        } else {
            parseSensorRate() ?: return
        }
        if (manual) {
            startManualStreaming(mode, sensorHz)
            return
        }
        hideKeyboard()
        connectionError = null
        withLocalNetworkPermission {
            beginAutoConnect(mode, sensorHz)
        }
    }

    private fun startManualStreaming(mode: String, sensorHz: Int) {
        val webcam = mode == MODE_WEBCAM
        val host = hostField.text.toString().trim()
        if (host.isEmpty()) {
            toast("Enter the desktop IP address")
            hostField.requestFocus()
            return
        }
        val checkedCameraPort = parsePort(cameraPortField, DEFAULT_CAMERA_PORT) ?: return
        val checkedImuPort: Int
        val checkedVideoPort: Int
        if (webcam) {
            try {
                DesktopEndpoint.parse(host, checkedCameraPort, "/camera")
            } catch (error: Exception) {
                toast(error.message ?: "Invalid desktop address")
                hostField.requestFocus()
                return
            }
            checkedImuPort = imuPortField.text.toString().trim().toIntOrNull()
                ?.takeIf { it in 1..65535 } ?: DEFAULT_IMU_PORT
            checkedVideoPort = videoPortField.text.toString().trim().toIntOrNull()
                ?.takeIf { it in 1..65535 } ?: DEFAULT_VIDEO_PORT
        } else {
            checkedImuPort = parsePort(imuPortField, DEFAULT_IMU_PORT) ?: return
            checkedVideoPort = parsePort(videoPortField, DEFAULT_VIDEO_PORT) ?: return
            try {
                DesktopEndpoint.parse(host, checkedImuPort)
            } catch (error: Exception) {
                toast(error.message ?: "Invalid desktop address")
                hostField.requestFocus()
                return
            }
        }
        savePreferences(
            host,
            checkedImuPort,
            checkedVideoPort,
            checkedCameraPort,
            sensorHz,
            mode,
        )
        hideKeyboard()
        updateDesktopStatusText()
        withLocalNetworkPermission {
            beginManualConnect(
                host,
                checkedImuPort,
                checkedVideoPort,
                checkedCameraPort,
                mode,
                sensorHz,
            )
        }
    }

    private fun beginManualConnect(
        host: String,
        imuPort: Int,
        videoPort: Int,
        cameraPort: Int,
        mode: String,
        sensorHz: Int,
    ) {
        if (connecting) return
        connecting = true
        connectGeneration += 1
        val generation = connectGeneration
        busyStatus = "Finding desktop at $host…"
        connectionError = null
        startButton.isEnabled = false
        stopButton.isEnabled = true
        showControls()
        updateStatus()
        val transport = DesktopDiscovery.effectiveTransport(host)
        probeAndConnect(
            host,
            imuPort,
            videoPort,
            cameraPort,
            mode,
            sensorHz,
            generation,
            transport,
        )
    }

    private fun launchWebcam(
        host: String,
        port: Int,
        token: String,
        mode: CameraModeRequest,
        cameraId: String?,
    ) {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) !=
            PackageManager.PERMISSION_GRANTED
        ) {
            pendingWebcamStart = { startWebcam(host, port, token, mode, cameraId) }
            startButton.isEnabled = false
            busyStatus = "Waiting for camera permission…"
            cameraBad = false
            cameraStatus = "Waiting for camera permission…"
            showControls()
            updateStatus()
            cameraPermission.launch(Manifest.permission.CAMERA)
        } else {
            startWebcam(host, port, token, mode, cameraId)
        }
    }

    private fun beginAutoConnect(mode: String, sensorHz: Int) {
        if (connecting) return
        connecting = true
        connectGeneration += 1
        val generation = connectGeneration
        busyStatus = "Searching for your desktop…"
        connectionError = null
        startButton.isEnabled = false
        stopButton.isEnabled = true
        showControls()
        updateStatus()
        val phoneId = peerStore.phoneId()
        val discoveryPort = PairingProtocol.DEFAULT_CONTROL_PORT
        Thread({
                val preferredDesktopId =
                prefs.getString(KEY_DESKTOP_ID, "").orEmpty()
            val desktops = try {
                DesktopDiscovery.discover(
                    phoneId,
                    discoveryPort,
                    preferredDesktopId = preferredDesktopId,
                    context = applicationContext,
                )
            } catch (_: Exception) {
                emptyList()
            }
            mainHandler.post {
                if (!isAttemptCurrent(generation)) return@post
                handleDiscoveredDesktops(desktops, mode, sensorHz, generation)
            }
        }, "openvrcardboard-discovery").apply { isDaemon = true }.start()
    }

    private fun isAttemptCurrent(generation: Int): Boolean =
        !destroyed && generation == connectGeneration

    private fun handleDiscoveredDesktops(
        desktops: List<DesktopInfo>,
        mode: String,
        sensorHz: Int,
        generation: Int,
    ) {
        if (!isAttemptCurrent(generation)) return
        if (desktops.isEmpty()) {
            val savedHost = prefs.getString(KEY_HOST, "").orEmpty().trim()
            if (savedHost.isNotEmpty()) {
                val savedTransport = prefs.getString(KEY_LAST_TRANSPORT, "").orEmpty()
                val transport = DesktopDiscovery.effectiveTransport(
                    savedHost,
                    savedTransport,
                )
                busyStatus = "Finding desktop at $savedHost…"
                updateStatus()
                probeAndConnect(
                    savedHost,
                    prefs.getInt(KEY_IMU_PORT, DEFAULT_IMU_PORT),
                    prefs.getInt(KEY_VIDEO_PORT, DEFAULT_VIDEO_PORT),
                    prefs.getInt(KEY_CAMERA_PORT, DEFAULT_CAMERA_PORT),
                    mode,
                    sensorHz,
                    generation,
                    transport,
                )
            } else {
                failAutoConnect(getString(R.string.no_desktop_found), generation)
            }
            return
        }
        val savedId = prefs.getString(KEY_DESKTOP_ID, "").orEmpty()
        val pairedDesktop = desktops.firstOrNull { it.desktopId == savedId }
        if (pairedDesktop != null) {
            startConnectThread(pairedDesktop, mode, sensorHz, generation)
            return
        }
        if (desktops.size == 1) {
            startConnectThread(desktops[0], mode, sensorHz, generation)
            return
        }
        val labels = desktops.map { desktop ->
            val route = DesktopDiscovery.transportLabel(desktop.transport)
                .ifEmpty { desktop.host }
            if (desktop.transport == DesktopDiscovery.TRANSPORT_LAN) {
                "${desktop.desktopName} · $route · ${desktop.host}"
            } else {
                "${desktop.desktopName} · $route"
            }
        }.toTypedArray()
        desktopChooserDialog?.dismiss()
        desktopChooserDialog = AlertDialog.Builder(this)
            .setTitle(R.string.choose_desktop_title)
            .setItems(labels) { _, which ->
                if (!isAttemptCurrent(generation)) return@setItems
                val chosen = desktops.getOrNull(which) ?: return@setItems
                startConnectThread(chosen, mode, sensorHz, generation)
            }
            .setOnCancelListener {
                failAutoConnect("Connection cancelled", generation, error = false)
            }
            .setOnDismissListener {
                desktopChooserDialog = null
            }
            .show()
    }

    private fun startConnectThread(
        desktop: DesktopInfo,
        mode: String,
        sensorHz: Int,
        generation: Int,
    ) {
        busyStatus = "Connecting to ${desktop.desktopName}…"
        updateStatus()
        Thread(
            { resolveAndLaunch(desktop, mode, sensorHz, generation, preservePorts = false) },
            "openvrcardboard-connect",
        ).apply { isDaemon = true }.start()
    }

    private fun probeAndConnect(
        host: String,
        imuPort: Int,
        videoPort: Int,
        cameraPort: Int,
        mode: String,
        sensorHz: Int,
        generation: Int,
        transport: String,
    ) {
        val phoneId = peerStore.phoneId()
        Thread({
            val probed = DesktopDiscovery.probeHost(
                phoneId,
                host,
                PairingProtocol.DEFAULT_CONTROL_PORT,
                timeoutMs = 2000,
                transport = transport,
            )
            if (probed == null) {
                mainHandler.post {
                    failAutoConnect(
                        "Could not reach the desktop at $host — check the " +
                            "address and that the desktop app is running",
                        generation,
                    )
                }
                return@Thread
            }
            val target = probed.copy(
                host = host,
                imuPort = imuPort,
                videoPort = videoPort,
                cameraPort = cameraPort,
            )
            mainHandler.post {
                if (!isAttemptCurrent(generation)) return@post
                busyStatus = "Connecting to ${target.desktopName}…"
                updateStatus()
            }
            resolveAndLaunch(target, mode, sensorHz, generation, preservePorts = true)
        }, "openvrcardboard-connect").apply { isDaemon = true }.start()
    }

    private fun resolveAndLaunch(
        desktop: DesktopInfo,
        mode: String,
        sensorHz: Int,
        generation: Int,
        preservePorts: Boolean,
    ) {
        val phoneId = peerStore.phoneId()
        val phoneName = "${Build.MANUFACTURER} ${Build.MODEL}".trim()
            .ifEmpty { "Android phone" }
        try {
            var target = desktop
            var token = peerStore.tokenFor(target.desktopId)
            var needsPairing = token.isEmpty()
            if (!needsPairing) {
                when (val auth = DesktopControl.authenticate(target, phoneId, token)) {
                    is DesktopControl.AuthResult.Authenticated -> {
                        target = auth.desktop
                        token = auth.token
                    }
                    is DesktopControl.AuthResult.PairRequired -> {
                        target = auth.desktop
                        token = ""
                        peerStore.removePeer(target.desktopId)
                        needsPairing = true
                    }
                    is DesktopControl.AuthResult.Failed -> {
                        mainHandler.post {
                            failAutoConnect(auth.message, generation)
                        }
                        return
                    }
                }
            }
            if (needsPairing) {
                val code = PairingProtocol.randomCode()
                val nonce = PairingProtocol.randomHex(16)
                if (!askPairingApproval(target, code, generation)) {
                    mainHandler.post {
                        if (!isAttemptCurrent(generation)) return@post
                        failAutoConnect("Pairing cancelled", generation, error = false)
                    }
                    return
                }
                if (!isAttemptCurrent(generation)) return
                mainHandler.post {
                    if (!isAttemptCurrent(generation)) return@post
                    busyStatus = "Approve code $code on ${target.desktopName}…"
                    updateStatus()
                }
                var abort: (() -> Unit)? = null
                val pair = try {
                    DesktopControl.pair(
                        target,
                        phoneId,
                        phoneName,
                        code,
                        nonce,
                    ) { close ->
                        abort = close
                        pairingAbort = close
                    }
                } finally {
                    if (pairingAbort === abort) pairingAbort = null
                }
                when (pair) {
                    is DesktopControl.PairResult.Success -> {
                        target = pair.desktop
                        token = pair.token
                        peerStore.savePeer(target.desktopId, target.desktopName, token)
                    }
                    is DesktopControl.PairResult.Denied -> {
                        mainHandler.post {
                            if (!isAttemptCurrent(generation)) return@post
                            dismissPairingDialog()
                            failAutoConnect(
                                "Desktop declined pairing: ${pair.message}",
                                generation,
                            )
                        }
                        return
                    }
                    is DesktopControl.PairResult.Failed -> {
                        mainHandler.post {
                            if (!isAttemptCurrent(generation)) return@post
                            dismissPairingDialog()
                            failAutoConnect(pair.message, generation)
                        }
                        return
                    }
                }
            }
            if (preservePorts) {
                target = target.copy(
                    host = desktop.host,
                    imuPort = desktop.imuPort,
                    videoPort = desktop.videoPort,
                    cameraPort = desktop.cameraPort,
                    transport = desktop.transport,
                )
            }
            mainHandler.post {
                if (!isAttemptCurrent(generation)) return@post
                dismissPairingDialog()
                finishAutoConnect(target, token, mode, sensorHz, generation)
            }
        } catch (error: Exception) {
            mainHandler.post {
                failAutoConnect(
                    error.message ?: "Connection failed",
                    generation,
                )
            }
        }
    }

    private fun askPairingApproval(
        desktop: DesktopInfo,
        code: String,
        generation: Int,
    ): Boolean {
        val answer = ArrayBlockingQueue<Boolean>(1)
        pairingDecision = answer
        val groupedCode = code.chunked(3).joinToString(" ")
        var pairTapped = false
        mainHandler.post {
            if (!isAttemptCurrent(generation)) {
                answer.offer(false)
                return@post
            }
            dismissPairingDialog()
            val dialog = AlertDialog.Builder(this)
                .setTitle(R.string.pair_dialog_title)
                .setMessage(
                    "${desktop.desktopName}\n\nConfirmation code: $groupedCode\n\n" +
                        getString(R.string.pair_dialog_note),
                )
                .setPositiveButton(R.string.pair_dialog_pair) { _, _ -> answer.offer(true) }
                .setNegativeButton(R.string.cancel) { _, _ ->
                    if (pairTapped) {
                        pairingAbort?.invoke()
                        cancelAutoConnect(generation)
                    }
                    answer.offer(false)
                }
                .setOnCancelListener {
                    if (pairTapped) {
                        pairingAbort?.invoke()
                        cancelAutoConnect(generation)
                    }
                    answer.offer(false)
                }
                .create()
            dialog.setOnShowListener {
                val pairButton = dialog.getButton(AlertDialog.BUTTON_POSITIVE)
                pairButton.setOnClickListener {
                    if (pairTapped) return@setOnClickListener
                    pairTapped = true
                    answer.offer(true)
                    // Keep the code visible while the desktop approval is
                    // pending so both screens can be compared side by side.
                    pairButton.isEnabled = false
                    dialog.setMessage(
                        "Waiting for approval on ${desktop.desktopName}…\n\n" +
                            "Confirmation code: $groupedCode\n\n" +
                            getString(R.string.pair_dialog_waiting),
                    )
                }
            }
            dialog.show()
            pairingDialog = dialog
        }
        return try {
            val approved = answer.poll(180, TimeUnit.SECONDS) == true
            mainHandler.post {
                if (pairingDecision === answer) pairingDecision = null
                if (!approved && isAttemptCurrent(generation)) {
                    dismissPairingDialog()
                }
            }
            approved && isAttemptCurrent(generation)
        } catch (_: InterruptedException) {
            false
        }
    }

    private fun cancelAutoConnect(generation: Int) {
        if (!isAttemptCurrent(generation)) return
        connectGeneration += 1
        connecting = false
        busyStatus = null
        connectionError = null
        pairingDecision?.offer(false)
        pairingDecision = null
        pairingAbort = null
        dismissPairingDialog()
        dismissDesktopChooser()
        startButton.isEnabled = true
        stopButton.isEnabled = false
        showControls()
        updateStatus()
    }

    private fun dismissPairingDialog() {
        val dialog = pairingDialog
        pairingDialog = null
        try {
            dialog?.dismiss()
        } catch (_: Exception) {
        }
    }

    private fun dismissDesktopChooser() {
        val dialog = desktopChooserDialog
        desktopChooserDialog = null
        try {
            dialog?.dismiss()
        } catch (_: Exception) {
        }
    }

    private fun finishAutoConnect(
        target: DesktopInfo,
        token: String,
        mode: String,
        sensorHz: Int,
        generation: Int,
    ) {
        if (!isAttemptCurrent(generation)) return
        connecting = false
        busyStatus = null
        connectionError = null
        dismissDesktopChooser()
        val transport = DesktopDiscovery.effectiveTransport(
            target.host,
            target.transport,
        )
        val resolved = target.copy(transport = transport)
        // Only the real loopback ADB tunnel uses TCP; wireless and LAN
        // desktops stay on the low-latency UDP path.
        activeUseTcp = transport == DesktopDiscovery.TRANSPORT_USB
        hostField.setText(resolved.host)
        imuPortField.setText(formatInteger(resolved.imuPort))
        videoPortField.setText(formatInteger(resolved.videoPort))
        cameraPortField.setText(formatInteger(resolved.cameraPort))
        savePreferences(
            resolved.host,
            resolved.imuPort,
            resolved.videoPort,
            resolved.cameraPort,
            sensorHz,
            mode,
        )
        activeDesktopId = resolved.desktopId
        prefs.edit {
            putString(KEY_DESKTOP_ID, resolved.desktopId)
            putString(KEY_DESKTOP_NAME, resolved.desktopName)
            putString(KEY_LAST_TRANSPORT, resolved.transport)
            putBoolean(KEY_USE_TCP, activeUseTcp)
        }
        updateDesktopStatusText()
        launchResolvedTarget(resolved, token, mode, sensorHz)
    }

    private fun launchResolvedTarget(
        target: DesktopInfo,
        token: String,
        mode: String,
        sensorHz: Int,
    ) {
        if (mode == MODE_WEBCAM) {
            launchWebcam(
                target.host,
                target.cameraPort,
                token,
                selectedCameraMode(),
                selectedCameraId,
            )
        } else {
            startHeadset(
                target.host,
                target.imuPort,
                target.videoPort,
                sensorHz,
                token,
                activeUseTcp,
            )
        }
    }

    private fun failAutoConnect(
        message: String,
        generation: Int = connectGeneration,
        error: Boolean = true,
    ) {
        if (!isAttemptCurrent(generation)) return
        connecting = false
        busyStatus = null
        pairingDecision?.offer(false)
        pairingDecision = null
        dismissPairingDialog()
        dismissDesktopChooser()
        startButton.isEnabled = true
        stopButton.isEnabled = false
        if (error) {
            connectionError = message
        } else {
            connectionError = null
        }
        toast(message)
        showControls()
        updateStatus()
    }

    private fun handlePairingExpired(message: String) {
        val desktopId = activeDesktopId.ifEmpty {
            prefs.getString(KEY_DESKTOP_ID, "").orEmpty()
        }
        peerStore.removePeer(desktopId)
        if (running) stopStreaming(showPanel = true)
        imuNetworkWarning = ""
        videoDropWarning = ""
        connectionError = message
        startButton.isEnabled = true
        stopButton.isEnabled = false
        showControls()
        updateStatus()
        toast(message)
    }

    private fun requestNotificationPermissionIfNeeded() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU) return
        if (ContextCompat.checkSelfPermission(
                this,
                Manifest.permission.POST_NOTIFICATIONS,
            ) == PackageManager.PERMISSION_GRANTED
        ) {
            return
        }
        if (prefs.getBoolean(KEY_NOTIFICATION_ASKED, false)) return
        prefs.edit { putBoolean(KEY_NOTIFICATION_ASKED, true) }
        try {
            notificationPermission.launch(Manifest.permission.POST_NOTIFICATIONS)
        } catch (error: Exception) {
            Log.w(TAG, "could not request notification permission: ${error.message ?: error}")
        }
    }

    private fun startHeadset(
        host: String,
        imuPort: Int,
        videoPort: Int,
        sensorHz: Int,
        token: String,
        useTcp: Boolean,
    ) {
        busyStatus = null
        connectionError = null
        connecting = false
        running = true
        videoFrames = 0L
        displayStatsAt = 0L
        displayStatsFrames = 0L
        activeHost = host
        activeImuPort = imuPort
        activeVideoPort = videoPort
        activeUseTcp = useTcp
        Log.i(TAG, "headset streaming requested")
        imuBad = false
        videoBad = false
        cameraBad = false
        imuNetworkWarning = ""
        videoDropWarning = ""
        imuStatus = "IMU starting…"
        videoStatus = "Video connecting…"
        cameraStatus = "Camera mode off"
        startButton.isEnabled = false
        stopButton.isEnabled = true
        showControls()
        updateKeepScreenOn()
        videoSurface.visibility = View.GONE
        videoView.visibility = View.VISIBLE
        updateStatus()

        val senderHolder = arrayOfNulls<ImuSender>(1)
        val imuListener = object : ImuSender.Listener {
            override fun onImuStatus(message: String) {
                val owner = senderHolder[0] ?: return
                if (imuSender !== owner) return
                this@MainActivity.handleImuStatus(message, owner)
            }

            override fun onImuError(message: String) {
                val owner = senderHolder[0] ?: return
                if (imuSender !== owner) return
                this@MainActivity.handleImuError(message, owner)
            }

            override fun onImuWarning(message: String) {
                val owner = senderHolder[0] ?: return
                if (imuSender !== owner) return
                this@MainActivity.handleImuWarning(message, owner)
            }
        }
        val sender = ImuSender(
            host,
            imuPort,
            sensorHz,
            token,
            { displayRotation },
            imuListener,
            useTcp,
        )
        senderHolder[0] = sender
        imuSender = sender
        sender.start()

        val metrics = resources.displayMetrics
        val videoHolder = arrayOfNulls<VideoClient>(1)
        val videoListener = object : VideoClient.Listener {
            override fun onVideoStatus(message: String) {
                val owner = videoHolder[0] ?: return
                if (videoClient !== owner) return
                this@MainActivity.handleVideoStatus(message, owner)
            }

            override fun onVideoError(message: String) {
                val owner = videoHolder[0] ?: return
                if (videoClient !== owner) return
                this@MainActivity.handleVideoError(message, owner)
            }

            override fun onVideoFrame(bitmap: Bitmap, layout: Int) {
                val owner = videoHolder[0]
                if (owner == null || videoClient !== owner) {
                    if (owner != null) owner.release(bitmap) else bitmap.recycle()
                    return
                }
                this@MainActivity.handleVideoFrame(bitmap, layout, owner)
            }

            override fun onVideoFormat(format: VideoFormat) {
                val owner = videoHolder[0] ?: return
                if (videoClient !== owner) return
                this@MainActivity.handleVideoFormat(format, owner)
            }

            override fun onHardwareFrame() {
                val owner = videoHolder[0] ?: return
                if (videoClient !== owner) return
                this@MainActivity.handleHardwareFrame(owner)
            }

            override fun onVideoRecenter() {
                val owner = videoHolder[0] ?: return
                if (videoClient !== owner) return
                this@MainActivity.handleVideoRecenter(owner)
            }

            override fun onVideoDrops(dropped: Long) {
                val owner = videoHolder[0] ?: return
                if (videoClient !== owner) return
                this@MainActivity.handleVideoDrops(dropped, owner)
            }

            override fun onImuTransport(transport: String) {
                val owner = senderHolder[0] ?: return
                if (imuSender !== owner) return
                if (transport == "rtp_udp" && !activeUseTcp) {
                    owner.enableRtpImu()
                }
            }
        }
        val client = VideoClient(
            host,
            videoPort,
            token,
            sensorHz,
            metrics.widthPixels,
            metrics.heightPixels,
            videoListener,
            useTcp,
        )
        videoHolder[0] = client
        videoClient = client
        client.start()

        scheduleAutoHide(1500)
    }

    private fun startWebcam(
        host: String,
        port: Int,
        token: String,
        mode: CameraModeRequest,
        cameraId: String?,
    ) {
        if (running) return
        busyStatus = null
        connectionError = null
        connecting = false
        running = true
        videoFrames = 0L
        displayStatsAt = 0L
        displayStatsFrames = 0L
        activeHost = host
        activeCameraPort = port
        activeUseTcp = DesktopDiscovery.effectiveTransport(host) ==
            DesktopDiscovery.TRANSPORT_USB
        activeCameraId = cameraId
        Log.i(TAG, "camera streaming requested: ${mode.width}x${mode.height}@${mode.fps}")
        imuBad = false
        videoBad = false
        cameraBad = false
        imuNetworkWarning = ""
        videoDropWarning = ""
        imuStatus = "IMU off (camera mode)"
        videoStatus = "Display off (camera mode)"
        cameraStatus = "Camera connecting…"
        startButton.isEnabled = false
        stopButton.isEnabled = true
        showControls()
        updateKeepScreenOn()
        videoView.clear()
        videoSurface.visibility = View.GONE
        videoView.visibility = View.VISIBLE
        updateStatus()

        requestNotificationPermissionIfNeeded()
        startCameraService()
        val streamerHolder = arrayOfNulls<CameraStreamer>(1)
        val cameraListener = object : CameraStreamer.Listener {
            override fun onCameraStatus(message: String) {
                val owner = streamerHolder[0] ?: return
                if (cameraStreamer !== owner) return
                this@MainActivity.handleCameraStatus(message, owner)
            }

            override fun onCameraError(message: String) {
                val owner = streamerHolder[0] ?: return
                if (cameraStreamer !== owner) return
                this@MainActivity.handleCameraError(message, owner)
            }

            override fun onCameraFormat(width: Int, height: Int, fps: Int) {
                val owner = streamerHolder[0] ?: return
                if (cameraStreamer !== owner) return
                this@MainActivity.handleCameraFormat(width, height, fps, owner)
            }
        }
        val streamer = CameraStreamer(
            host,
            port,
            token,
            cameraListener,
            mode,
            cameraId,
            activeUseTcp,
        )
        streamerHolder[0] = streamer
        cameraStreamer = streamer
        streamer.start()
    }

    private fun stopStreaming(
        showPanel: Boolean = true,
        onStopped: (() -> Unit)? = null,
    ) {
        connectGeneration += 1
        connecting = false
        busyStatus = null
        connectionError = null
        pairingDecision?.offer(false)
        pairingDecision = null
        pairingAbort?.invoke()
        pairingAbort = null
        if (onStopped == null) {
            webcamRestartToken += 1
            webcamRestartPending = false
        }
        cancelPendingAutostart()
        dismissPairingDialog()
        dismissDesktopChooser()
        running = false
        pendingWebcamStart = null
        pendingLocalNetworkStart = null
        mainHandler.removeCallbacks(autoHidePanel)

        val sender = imuSender
        imuSender = null
        sender?.stop()

        val client = videoClient
        videoClient = null
        client?.stop()

        val streamer = cameraStreamer
        cameraStreamer = null
        if (streamer == null) {
            onStopped?.invoke()
        } else {
            streamer.stop {
                if (onStopped != null) {
                    mainHandler.post {
                        if (!destroyed) onStopped()
                    }
                }
            }
        }
        stopCameraService()

        clearPendingFrame()
        client?.setSurface(null)
        hardwareActive = false
        videoView.clear()
        videoSurface.visibility = View.GONE
        videoView.visibility = View.VISIBLE

        imuStatus = "IMU stopped"
        videoStatus = "Video stopped"
        cameraStatus = "Camera stopped"
        imuBad = false
        videoBad = false
        cameraBad = false
        imuNetworkWarning = ""
        videoDropWarning = ""
        startButton.isEnabled = true
        stopButton.isEnabled = false
        // The pure viewer must never stay on screen after streaming stops.
        showControls()
        updateStatus()
    }

    private fun parsePort(field: EditText, fallback: Int): Int? {
        val text = field.text.toString().trim()
        val value = if (text.isEmpty()) fallback else text.toIntOrNull()
        if (value == null || value !in 1..65535) {
            toast("Ports must be between 1 and 65535")
            field.requestFocus()
            return null
        }
        return value
    }

    private fun parseSensorRate(): Int? {
        val text = sensorHzField.text.toString().trim()
        val value = if (text.isEmpty()) DEFAULT_SENSOR_HZ else text.toIntOrNull()
        if (value == null || value !in 10..400) {
            toast("Sensor rate must be between 10 and 400 Hz")
            sensorHzField.requestFocus()
            return null
        }
        return value
    }

    private fun hideKeyboard() {
        val focus = currentFocus ?: return
        val manager = getSystemService(Context.INPUT_METHOD_SERVICE) as InputMethodManager
        manager.hideSoftInputFromWindow(focus.windowToken, 0)
        focus.clearFocus()
    }

    // ------------------------------------------------------------------
    // IMU listener (sensor thread)
    // ------------------------------------------------------------------
    private fun handleImuStatus(message: String, owner: ImuSender) {
        mainHandler.post {
            if (destroyed || imuSender !== owner) return@post
            if (message.contains("packets") || message.contains("→")) imuBad = false
            imuStatus = message
            Log.i(TAG, "imu: $message")
            updateStatus()
        }
    }

    private fun handleImuError(message: String, owner: ImuSender) {
        mainHandler.post {
            if (destroyed || imuSender !== owner) return@post
            imuBad = true
            imuStatus = message
            imuNetworkWarning = ""
            showControls()
            updateStatus()
        }
    }

    private fun handleImuWarning(message: String, owner: ImuSender) {
        mainHandler.post {
            if (destroyed || imuSender !== owner) return@post
            if (imuNetworkWarning == message) return@post
            imuNetworkWarning = message
            if (message.isNotEmpty()) {
                Log.w(TAG, "imu network: $message")
            }
            updateStatus()
            scheduleAutoHide(1500)
        }
    }

    // ------------------------------------------------------------------
    // Video listener (OkHttp reader thread)
    // ------------------------------------------------------------------
    private fun handleVideoStatus(message: String, owner: VideoClient) {
        mainHandler.post {
            if (destroyed || videoClient !== owner) return@post
            if (message.startsWith("Video connected") || message.startsWith("Stream ")) {
                videoBad = false
            }
            videoStatus = message
            Log.i(TAG, "video: $message")
            updateStatus()
        }
    }

    private fun handleVideoError(message: String, owner: VideoClient) {
        mainHandler.post {
            if (destroyed || videoClient !== owner) return@post
            if (message == DesktopControl.PAIRING_EXPIRED_MESSAGE) {
                handlePairingExpired(message)
                return@post
            }
            videoBad = true
            videoStatus = message
            videoDropWarning = ""
            Log.w(TAG, "video error: $message")
            showControls()
            updateStatus()
        }
    }

    private fun handleVideoFrame(
        bitmap: Bitmap,
        layout: Int,
        client: VideoClient,
    ) {
        if (destroyed || !running || videoClient !== client) {
            client.release(bitmap)
            return
        }
        if (hardwareActive) {
            // A late JPEG frame after a fallback: show it and leave the
            // surface path; the next format message normally does this too.
            // Decode callbacks arrive on the decode thread, so mutate views
            // and the decoder surface on the UI thread.
            mainHandler.post {
                if (destroyed || !running || videoClient !== client) return@post
                if (hardwareActive) {
                    hardwareActive = false
                    videoSurface.visibility = View.GONE
                    videoView.visibility = View.VISIBLE
                    client.setSurface(null)
                }
            }
        }
        val frame = DisplayFrame(bitmap, layout) { client.release(bitmap) }
        val replaced = synchronized(frameLock) {
            val previous = pendingFrame
            pendingFrame = frame
            if (!framePosted) {
                framePosted = true
                mainHandler.post(frameRunnable)
            }
            previous
        }
        // Only the newest decoded frame is shown; release a frame that was
        // superseded before the UI thread could draw it back to the pool.
        replaced?.release?.invoke()
    }

    private fun handleVideoFormat(format: VideoFormat, owner: VideoClient) {
        mainHandler.post {
            if (destroyed || !running || videoClient !== owner) return@post
            formatCodec = format.codec
            formatWidth = format.width
            formatHeight = format.height
            formatLayout = format.layout
            if (format.codec == "jpeg") {
                hardwareActive = false
                owner.setSurface(null)
                videoSurface.visibility = View.GONE
                videoView.visibility = View.VISIBLE
            } else {
                hardwareActive = true
                videoView.visibility = View.GONE
                videoSurface.setVideoSize(format.width, format.height)
                videoSurface.visibility = View.VISIBLE
                val surface = videoSurface.holder.surface
                if (surface != null && surface.isValid) {
                    owner.setSurface(surface)
                }
                videoStatus = "Video ${format.codec.uppercase()} " +
                    "${format.width}x${format.height} @ ${format.fps} fps"
                updateStatus()
            }
            Log.i(
                TAG,
                "video format ${format.codec} ${format.width}x${format.height} " +
                    "layout=${format.layout} fps=${format.fps}",
            )
        }
    }

    private fun handleHardwareFrame(owner: VideoClient) {
        mainHandler.post {
            if (destroyed || !running || videoClient !== owner || !hardwareActive) {
                return@post
            }
            videoFrames += 1
            noteDisplayedFrame(formatWidth, formatHeight, formatLayout)
        }
    }

    private fun handleVideoRecenter(owner: VideoClient) {
        mainHandler.post {
            if (!destroyed && videoClient === owner) toast("Desktop recentered")
        }
    }

    private fun handleVideoDrops(dropped: Long, owner: VideoClient) {
        mainHandler.post {
            if (destroyed || videoClient !== owner) return@post
            val warning = StatusFormat.frameDropWarning(dropped)
            if (videoDropWarning == warning) return@post
            videoDropWarning = warning
            if (warning.isNotEmpty()) {
                Log.w(TAG, warning)
            }
            updateStatus()
            scheduleAutoHide(1500)
        }
    }

    // ------------------------------------------------------------------
    // Camera listener (camera / OkHttp threads)
    // ------------------------------------------------------------------
    private fun handleCameraStatus(message: String, owner: CameraStreamer) {
        mainHandler.post {
            if (destroyed || cameraStreamer !== owner) return@post
            if (message.contains("fps") || message.startsWith("Camera connected")) {
                cameraBad = false
            }
            cameraStatus = message
            Log.i(TAG, "camera: $message")
            updateStatus()
        }
    }

    private fun handleCameraError(message: String, owner: CameraStreamer) {
        mainHandler.post {
            if (destroyed || cameraStreamer !== owner) return@post
            if (message == DesktopControl.PAIRING_EXPIRED_MESSAGE) {
                handlePairingExpired(message)
                return@post
            }
            cameraBad = true
            cameraStatus = message
            Log.w(TAG, "camera error: $message")
            showControls()
            updateStatus()
        }
    }

    private fun handleCameraFormat(
        width: Int,
        height: Int,
        fps: Int,
        owner: CameraStreamer,
    ) {
        mainHandler.post {
            if (destroyed || cameraStreamer !== owner) return@post
            cameraStatus = "Camera ${width}×$height @ $fps fps"
            Log.i(TAG, "camera format ${width}x$height fps=$fps")
            updateStatus()
        }
    }

    private fun clearPendingFrame() {
        val pending = synchronized(frameLock) {
            val current = pendingFrame
            pendingFrame = null
            framePosted = false
            current
        }
        mainHandler.removeCallbacks(frameRunnable)
        pending?.release?.invoke()
    }

    // ------------------------------------------------------------------
    // Display / window
    // ------------------------------------------------------------------
    @Suppress("DEPRECATION")
    private fun resolveDisplay(): Display? {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            display
        } else {
            windowManager.defaultDisplay
        }
    }

    /**
     * Ask the panel for its highest refresh mode. Headset streaming needs
     * 90 Hz or more, and many phones keep 60 Hz unless an app requests a
     * high-refresh mode (such as 120 Hz) explicitly.
     */
    @Suppress("DEPRECATION")
    private fun applyPreferredRefreshRate() {
        val display = resolveDisplay() ?: return
        val modes = try {
            display.supportedModes
        } catch (_: Exception) {
            null
        }
        if (modes.isNullOrEmpty()) return
        val best = DisplayModeSelector.choose(
            modes.map {
                DisplayModeChoice(
                    modeId = it.modeId,
                    width = it.physicalWidth,
                    height = it.physicalHeight,
                    refreshRateHz = it.refreshRate,
                )
            },
        ) ?: return
        val params = window.attributes
        if (params.preferredDisplayModeId != best.modeId) {
            params.preferredDisplayModeId = best.modeId
            window.attributes = params
        }
        val current = try {
            display.refreshRate
        } catch (_: Exception) {
            best.refreshRateHz
        }
        Log.i(
            TAG,
            StatusFormat.displayModeLog(
                best.modeId,
                best.width,
                best.height,
                best.refreshRateHz,
                current,
            ),
        )
    }

    private fun updateKeepScreenOn() {
        // Headset mode looks at the phone screen and keeps it awake. Camera
        // mode can be left with the screen off (in a pocket/holder) because
        // the foreground CameraService keeps the capture pipeline alive.
        if (isWebcamMode()) {
            window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        } else {
            window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        }
    }

    private fun startCameraService() {
        try {
            ContextCompat.startForegroundService(
                this,
                Intent(this, CameraService::class.java),
            )
        } catch (exc: Exception) {
            Log.w(TAG, "camera foreground service failed to start: ${exc.message ?: exc}")
        }
    }

    private fun stopCameraService() {
        try {
            stopService(Intent(this, CameraService::class.java))
        } catch (exc: Exception) {
            Log.w(TAG, "camera foreground service failed to stop: ${exc.message ?: exc}")
        }
    }

    private fun enterImmersiveMode() {
        val controller = WindowInsetsControllerCompat(window, window.decorView)
        controller.hide(WindowInsetsCompat.Type.systemBars())
        controller.systemBarsBehavior =
            WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
    }

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        if (hasFocus) enterImmersiveMode()
    }

    override fun onResume() {
        super.onResume()
        updateKeepScreenOn()
        displayManager?.registerDisplayListener(displayListener, mainHandler)
        displayRotation = resolveDisplay()?.rotation ?: displayRotation
        if (running) applyPreferredRefreshRate()
        resolvePendingInstallPermission()
    }

    override fun onPause() {
        displayManager?.unregisterDisplayListener(displayListener)
        super.onPause()
    }

    override fun onDestroy() {
        destroyed = true
        stopStreaming(showPanel = false)
        if (::updateManager.isInitialized) updateManager.close()
        try {
            unregisterReceiver(stopStreamingReceiver)
        } catch (_: Exception) {
        }
        try {
            unregisterReceiver(installStatusReceiver)
        } catch (_: Exception) {
        }
        mainHandler.removeCallbacksAndMessages(null)
        super.onDestroy()
    }

    // ------------------------------------------------------------------
    // Helpers
    // ------------------------------------------------------------------
    private fun setTextIfChanged(view: TextView, text: CharSequence) {
        if (view.text.toString() != text.toString()) {
            view.text = text
        }
    }

    private fun showControls() {
        if (!::controlsScreen.isInitialized) return
        controlsScreen.visibility = View.VISIBLE
        viewerScreen.visibility = View.GONE
        returnToViewerButton.visibility =
            if (running && !isWebcamMode()) View.VISIBLE else View.GONE
    }

    private fun showViewerIfStreaming(): Boolean {
        if (!running || isWebcamMode() || !::viewerScreen.isInitialized) return false
        controlsScreen.visibility = View.GONE
        viewerScreen.visibility = View.VISIBLE
        returnToViewerButton.visibility = View.GONE
        mainHandler.removeCallbacks(autoHidePanel)
        return true
    }

    private fun isViewerVisible(): Boolean =
        ::viewerScreen.isInitialized && viewerScreen.visibility == View.VISIBLE

    private fun scheduleAutoHide(delayMs: Long) {
        mainHandler.removeCallbacks(autoHidePanel)
        if (running && !isWebcamMode() && !isAccessibilityActive()) {
            mainHandler.postDelayed(autoHidePanel, delayMs)
        }
    }

    private fun isAccessibilityActive(): Boolean {
        val manager = getSystemService(AccessibilityManager::class.java) ?: return false
        return manager.isEnabled || manager.isTouchExplorationEnabled
    }

    private fun announceStatusIfChanged(message: String) {
        val previous = lastStatusAnnouncement
        if (previous == message) return
        lastStatusAnnouncement = message
        if (previous == null || message.isEmpty()) return
        controlsScreen.announceForAccessibility(message)
    }

    private fun isPendingStatus(message: String): Boolean =
        listOf("connect", "start", "wait", "idle").any {
            message.contains(it, ignoreCase = true)
        }

    private fun updateStatus() {
        updateDesktopStatusText()
        val busy = busyStatus
        if (busy != null) {
            setTextIfChanged(statusText, busy)
            statusText.setTextColor(getColor(R.color.status_warning))
            announceStatusIfChanged(busy)
            return
        }
        if (!running) {
            val error = connectionError
            if (error != null) {
                setTextIfChanged(statusText, error)
                statusText.setTextColor(getColor(R.color.status_error))
                announceStatusIfChanged("Connection failed: $error")
                return
            }
        }
        val webcam = isWebcamMode()
        val warnings = activeWarningText()
        val summary = if (webcam) {
            listOf(cameraStatus, warnings)
                .filter { it.isNotEmpty() }
                .joinToString("\n")
        } else {
            listOf(imuStatus, videoStatus, warnings)
                .filter { it.isNotEmpty() }
                .joinToString("\n")
        }
        setTextIfChanged(statusText, summary)
        val bad = if (webcam) cameraBad else imuBad || videoBad
        val hasWarning = running && warnings.isNotEmpty()
        val pending = isPendingStatus(summary)
        val color = when {
            bad -> R.color.status_error
            hasWarning -> R.color.status_warning
            running && pending -> R.color.status_warning
            running -> R.color.status_good
            else -> R.color.on_surface_variant
        }
        statusText.setTextColor(getColor(color))
        val announcement = when {
            !running && connectionError != null -> "Connection failed: $connectionError"
            !running && bad -> if (webcam) cameraStatus else "$imuStatus\n$videoStatus"
            !running -> if (lastStatusAnnouncement.isNullOrEmpty()) {
                ""
            } else {
                "Streaming stopped"
            }
            bad -> if (webcam) {
                "Camera error: $cameraStatus"
            } else if (videoBad) {
                "Video error: $videoStatus"
            } else {
                "IMU error: $imuStatus"
            }
            hasWarning -> warnings
            pending -> if (webcam) "Camera connecting" else "Connecting to desktop"
            webcam -> "Camera streaming"
            else -> "Streaming to desktop"
        }
        announceStatusIfChanged(announcement)
    }

    // ------------------------------------------------------------------
    // In-app update (GitHub release APK)
    // ------------------------------------------------------------------
    private fun setUpdateStatus(text: CharSequence) {
        setTextIfChanged(updateStatusText, text)
    }

    private fun setUpdateButton(
        text: CharSequence,
        action: UpdateAction,
        enabled: Boolean = true,
    ) {
        updateButton.text = text
        updateButton.isEnabled = enabled
        updateAction = action
    }

    private fun onUpdateButtonClicked() {
        when (updateAction) {
            UpdateAction.CHECK -> updateManager.check(currentVersion, manual = true)
            UpdateAction.DOWNLOAD -> {
                val release = latestRelease ?: return
                updateManager.downloadAndInstall(release)
            }
            UpdateAction.GRANT_PERMISSION -> openInstallPermissionSettings()
            UpdateAction.RETRY_INSTALL -> {
                val apk = downloadedApk ?: return
                if (!apk.isFile) {
                    setUpdateStatus(getString(R.string.update_download_failed, "file missing"))
                    setUpdateButton(getString(R.string.update_check), UpdateAction.CHECK)
                    return
                }
                startUpdateInstall(apk, downloadedVersion)
            }
            UpdateAction.BUSY -> Unit
        }
    }

    private fun startUpdateInstall(apk: File, version: String) {
        installPendingConfirmation = false
        permissionApk = null
        permissionVersion = ""
        updateProgress.visibility = View.GONE
        setUpdateButton(getString(R.string.update_installing), UpdateAction.BUSY, enabled = false)
        updateManager.install(apk, version)
    }

    private fun openInstallPermissionSettings() {
        val intent = Intent(
            Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES,
            Uri.parse("package:$packageName"),
        )
        try {
            installPermissionLauncher.launch(intent)
        } catch (error: Exception) {
            Log.w(TAG, "could not open install permission settings: ${error.message ?: error}")
            toast(getString(R.string.update_unknown_sources_toast))
            openAppSettings()
        }
    }

    private fun resolvePendingInstallPermission() {
        if (!::updateManager.isInitialized) return
        val apk = permissionApk ?: return
        if (!updateManager.canInstallPackages()) return
        val version = permissionVersion
        permissionApk = null
        permissionVersion = ""
        startUpdateInstall(apk, version)
    }

    private fun handleUpdateEvent(event: UpdateManager.Event) {
        when (event) {
            is UpdateManager.Event.Checking -> {
                setUpdateStatus(getString(R.string.update_checking))
                setUpdateButton(
                    getString(R.string.update_checking),
                    UpdateAction.BUSY,
                    enabled = false,
                )
            }
            is UpdateManager.Event.CheckFinished -> {
                val release = event.release
                if (release != null) latestRelease = release
                if (release != null && event.error == null) {
                    if (AppUpdate.isNewer(currentVersion, release.version) &&
                        release.apk != null
                    ) {
                        setUpdateStatus(getString(R.string.update_available, release.version))
                        setUpdateButton(getString(R.string.update_download), UpdateAction.DOWNLOAD)
                    } else {
                        setUpdateStatus(
                            if (event.manual) {
                                getString(R.string.update_up_to_date, currentVersion)
                            } else {
                                getString(R.string.update_version, currentVersion)
                            },
                        )
                        setUpdateButton(getString(R.string.update_check), UpdateAction.CHECK)
                    }
                } else {
                    val error = event.error
                    if (event.manual && !error.isNullOrBlank()) {
                        setUpdateStatus(getString(R.string.update_check_failed, error))
                    } else {
                        setUpdateStatus(getString(R.string.update_version, currentVersion))
                    }
                    setUpdateButton(getString(R.string.update_check), UpdateAction.CHECK)
                }
            }
            is UpdateManager.Event.Downloading -> {
                updateProgress.visibility = View.VISIBLE
                updateProgress.progress = 0
                setUpdateStatus(getString(R.string.update_downloading, event.version))
                setUpdateButton(
                    getString(R.string.update_downloading, event.version),
                    UpdateAction.BUSY,
                    enabled = false,
                )
            }
            is UpdateManager.Event.DownloadProgress -> {
                val percent = if (event.totalBytes > 0) {
                    ((event.bytesRead * 100) / event.totalBytes).toInt().coerceIn(0, 100)
                } else {
                    0
                }
                updateProgress.visibility = View.VISIBLE
                updateProgress.progress = percent
                setUpdateStatus(
                    getString(R.string.update_downloading_progress, event.version, percent),
                )
            }
            is UpdateManager.Event.ReadyToInstall -> {
                downloadedApk = event.apk
                downloadedVersion = event.release.version
                latestRelease = event.release
                updateProgress.visibility = View.GONE
                setUpdateStatus(getString(R.string.update_downloaded, event.release.version))
                startUpdateInstall(event.apk, event.release.version)
            }
            is UpdateManager.Event.DownloadFailed -> {
                updateProgress.visibility = View.GONE
                setUpdateStatus(getString(R.string.update_download_failed, event.message))
                if (latestRelease?.apk != null) {
                    setUpdateButton(getString(R.string.update_download), UpdateAction.DOWNLOAD)
                } else {
                    setUpdateButton(getString(R.string.update_check), UpdateAction.CHECK)
                }
            }
            is UpdateManager.Event.PermissionRequired -> {
                downloadedApk = event.apk
                downloadedVersion = event.version
                permissionApk = event.apk
                permissionVersion = event.version
                updateProgress.visibility = View.GONE
                setUpdateStatus(getString(R.string.update_permission_required))
                setUpdateButton(
                    getString(R.string.update_grant_permission),
                    UpdateAction.GRANT_PERMISSION,
                )
            }
            is UpdateManager.Event.InstallStarted -> {
                if (!installPendingConfirmation) {
                    setUpdateStatus(getString(R.string.update_install_started, event.version))
                }
                setUpdateButton(
                    getString(R.string.update_installing),
                    UpdateAction.BUSY,
                    enabled = false,
                )
            }
            is UpdateManager.Event.InstallPendingConfirmation -> {
                installPendingConfirmation = true
                setUpdateStatus(getString(R.string.update_install_confirm))
                setUpdateButton(
                    getString(R.string.update_installing),
                    UpdateAction.BUSY,
                    enabled = false,
                )
            }
            is UpdateManager.Event.InstallFailed -> {
                installPendingConfirmation = false
                updateProgress.visibility = View.GONE
                setUpdateStatus(getString(R.string.update_install_failed, event.message))
                if (downloadedApk?.isFile == true) {
                    setUpdateButton(
                        getString(R.string.update_install_retry),
                        UpdateAction.RETRY_INSTALL,
                    )
                } else {
                    setUpdateButton(getString(R.string.update_check), UpdateAction.CHECK)
                }
            }
            is UpdateManager.Event.InstallSucceeded -> {
                installPendingConfirmation = false
                updateProgress.visibility = View.GONE
                currentVersion = updateManager.currentVersionName()
                versionBadge.text = getString(R.string.version_badge, currentVersion)
                setUpdateStatus(getString(R.string.update_install_success))
                setUpdateButton(getString(R.string.update_check), UpdateAction.CHECK)
            }
        }
    }

    private fun toast(message: String) {
        Toast.makeText(this, message, Toast.LENGTH_SHORT).show()
    }
}
