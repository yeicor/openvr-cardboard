package com.github.yeicor.openvrcardboard

import android.annotation.SuppressLint
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.net.wifi.WifiManager
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat

/**
 * Foreground service that keeps Camera mode alive while the screen is off or
 * another app is in front.
 *
 * Android treats a background process without a foreground-service
 * declaration as unable to keep using the camera, and Doze/screen-off can
 * suspend the CPU and Wi-Fi radio. Camera mode is a long-running capture
 * session, so this service promotes the process with the ``camera`` foreground
 * type and holds a partial wake lock plus a high-performance Wi-Fi lock. The
 * actual Camera2/MediaCodec pipeline stays owned by ``MainActivity`` so a
 * configuration change or activity pause does not tear it down.
 */
class CameraService : Service() {
    companion object {
        private const val TAG = "OpenVRCardboard"
        private const val CHANNEL_ID = "openvrcardboard_camera"
        private const val NOTIFICATION_ID = 4201
        private const val WAKELOCK_TAG = "OpenVRCardboard:camera"
        const val ACTION_STOP = "com.github.yeicor.openvrcardboard.action.STOP_CAMERA"
        const val BROADCAST_STOP_STREAMING =
            "com.github.yeicor.openvrcardboard.action.STOP_STREAMING"
    }

    private var wakeLock: PowerManager.WakeLock? = null
    private var wifiLock: WifiManager.WifiLock? = null
    private var foregroundStarted = false

    override fun onCreate() {
        super.onCreate()
        val manager = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        val channel = NotificationChannel(
            CHANNEL_ID,
            getString(R.string.camera_service_channel_name),
            NotificationManager.IMPORTANCE_LOW,
        ).apply {
            description = getString(R.string.camera_service_channel_description)
            setShowBadge(false)
        }
        manager.createNotificationChannel(channel)
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            sendBroadcast(
                Intent(BROADCAST_STOP_STREAMING).setPackage(packageName),
            )
            stopSelf()
            return START_NOT_STICKY
        }
        if (!foregroundStarted) {
            try {
                ServiceCompat.startForeground(
                    this,
                    NOTIFICATION_ID,
                    buildNotification(),
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                        ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA
                    } else {
                        0
                    },
                )
                foregroundStarted = true
            } catch (exc: Exception) {
                Log.w(
                    TAG,
                    "camera foreground service could not start: ${exc.message ?: exc}",
                )
                stopSelf()
                return START_NOT_STICKY
            }
        }
        acquireLocks()
        return START_NOT_STICKY
    }

    override fun onTaskRemoved(rootIntent: Intent?) {
        // Swiping the activity away ends the capture session instead of
        // leaving an unattended camera foreground service running.
        sendBroadcast(Intent(BROADCAST_STOP_STREAMING).setPackage(packageName))
        stopSelf()
        super.onTaskRemoved(rootIntent)
    }

    private fun buildNotification(): Notification {
        val openApp = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java).apply {
                flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
            },
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
        val stop = PendingIntent.getService(
            this,
            1,
            Intent(this, CameraService::class.java).setAction(ACTION_STOP),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_stat_camera)
            .setContentTitle(getString(R.string.camera_service_title))
            .setContentText(getString(R.string.camera_service_text))
            .setContentIntent(openApp)
            .setOngoing(true)
            .setCategory(NotificationCompat.CATEGORY_SERVICE)
            .setPriority(NotificationCompat.PRIORITY_LOW)
            .setShowWhen(false)
            .addAction(R.drawable.ic_close, getString(R.string.stop), stop)
            .build()
    }

    @SuppressLint("WakelockTimeout") // Held only for the active capture session; released in onDestroy.
    private fun acquireLocks() {
        if (wakeLock?.isHeld != true) {
            try {
                val power = getSystemService(Context.POWER_SERVICE) as PowerManager
                wakeLock = power.newWakeLock(
                    PowerManager.PARTIAL_WAKE_LOCK,
                    WAKELOCK_TAG,
                ).apply {
                    setReferenceCounted(false)
                    acquire()
                }
                Log.i(TAG, "camera wake lock acquired")
            } catch (exc: Exception) {
                Log.w(TAG, "camera wake lock unavailable: ${exc.message ?: exc}")
            }
        }
        if (wifiLock?.isHeld != true) {
            try {
                @Suppress("DEPRECATION")
                val wifi = applicationContext.getSystemService(Context.WIFI_SERVICE) as WifiManager
                @Suppress("DEPRECATION")
                wifiLock = wifi.createWifiLock(
                    WifiManager.WIFI_MODE_FULL_HIGH_PERF,
                    WAKELOCK_TAG,
                ).apply {
                    setReferenceCounted(false)
                    acquire()
                }
                Log.i(TAG, "camera Wi-Fi lock acquired")
            } catch (exc: Exception) {
                // Some OEMs restrict Wi-Fi locks; the partial wake lock and
                // foreground service still keep the capture pipeline alive.
                Log.w(TAG, "camera Wi-Fi lock unavailable: ${exc.message ?: exc}")
            }
        }
    }

    private fun releaseLocks() {
        try {
            wakeLock?.let { lock ->
                if (lock.isHeld) lock.release()
            }
        } catch (_: Exception) {
        }
        wakeLock = null
        try {
            wifiLock?.let { lock ->
                if (lock.isHeld) lock.release()
            }
        } catch (_: Exception) {
        }
        wifiLock = null
    }

    override fun onDestroy() {
        releaseLocks()
        if (foregroundStarted) {
            @Suppress("DEPRECATION")
            stopForeground(true)
            foregroundStarted = false
        }
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null
}
