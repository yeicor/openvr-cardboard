package com.github.yeicor.openvrcardboard

import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.content.pm.PackageInstaller
import android.content.pm.PackageManager
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.util.Log
import okhttp3.Call
import okhttp3.OkHttpClient
import okhttp3.Request
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.security.MessageDigest
import java.util.Locale
import java.util.concurrent.TimeUnit

/**
 * Checks GitHub releases, downloads the signed Android APK and submits it to
 * Android's PackageInstaller session API.
 *
 * Android always shows its own confirmation dialog for an update; everything
 * before that prompt (finding the update, downloading with progress, verifying
 * the digest and preparing the install session) stays inside the app.
 */
internal class UpdateManager(
    context: Context,
    private val listener: (Event) -> Unit,
) {
    sealed class Event {
        data class Checking(val manual: Boolean) : Event()
        data class CheckFinished(
            val release: AppUpdate.Release?,
            val error: String?,
            val manual: Boolean,
        ) : Event()

        data class Downloading(val version: String) : Event()
        data class DownloadProgress(
            val version: String,
            val bytesRead: Long,
            val totalBytes: Long,
        ) : Event()

        data class ReadyToInstall(
            val release: AppUpdate.Release,
            val apk: File,
        ) : Event()

        data class DownloadFailed(val version: String, val message: String) : Event()
        data class PermissionRequired(
            val version: String,
            val apk: File,
        ) : Event()

        data class InstallStarted(val version: String) : Event()
        data class InstallPendingConfirmation(val version: String) : Event()
        data class InstallFailed(val version: String, val message: String) : Event()
        data class InstallSucceeded(val version: String) : Event()
    }

    companion object {
        const val ACTION_INSTALL_STATUS =
            "com.github.yeicor.openvrcardboard.action.INSTALL_STATUS"
        private const val TAG = "OpenVRCardboard"
        private const val MAX_UPDATE_BYTES = 512L * 1024L * 1024L
    }

    private val appContext = context.applicationContext
    private val mainHandler = Handler(Looper.getMainLooper())
    private val http = OkHttpClient.Builder()
        .connectTimeout(12, TimeUnit.SECONDS)
        .readTimeout(30, TimeUnit.SECONDS)
        .writeTimeout(30, TimeUnit.SECONDS)
        .build()

    @Volatile
    private var closed = false
    @Volatile
    private var checkCall: Call? = null
    @Volatile
    private var downloadCall: Call? = null
    @Volatile
    private var activeInstallVersion = ""

    fun close() {
        closed = true
        try {
            checkCall?.cancel()
        } catch (_: Exception) {
        }
        try {
            downloadCall?.cancel()
        } catch (_: Exception) {
        }
        mainHandler.removeCallbacksAndMessages(null)
    }

    fun currentVersionName(): String {
        return try {
            val info = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                appContext.packageManager.getPackageInfo(
                    appContext.packageName,
                    PackageManager.PackageInfoFlags.of(0),
                )
            } else {
                @Suppress("DEPRECATION")
                appContext.packageManager.getPackageInfo(appContext.packageName, 0)
            }
            info.versionName.orEmpty().ifBlank { "0" }
        } catch (_: Exception) {
            "0"
        }
    }

    private fun emit(event: Event) {
        if (closed) return
        mainHandler.post {
            if (!closed) listener(event)
        }
    }

    fun check(currentVersion: String, manual: Boolean) {
        if (closed) return
        emit(Event.Checking(manual))
        Thread({
            val request = Request.Builder()
                .url(AppUpdate.RELEASES_LATEST_URL)
                .header("User-Agent", "${AppUpdate.USER_AGENT}/${currentVersion}")
                .header("Accept", "application/vnd.github+json")
                .build()
            val call = http.newCall(request)
            checkCall = call
            try {
                call.execute().use { response ->
                    if (!response.isSuccessful) {
                        throw IOException("GitHub returned HTTP ${response.code}")
                    }
                    val body = response.body.string()
                    val release = AppUpdate.parseRelease(body)
                    if (release == null) {
                        emit(Event.CheckFinished(null, "invalid release metadata", manual))
                    } else if (
                        release.apk == null &&
                        AppUpdate.isNewer(currentVersion, release.version)
                    ) {
                        emit(
                            Event.CheckFinished(
                                release,
                                "release ${release.tagName} has no Android APK",
                                manual,
                            ),
                        )
                    } else {
                        emit(Event.CheckFinished(release, null, manual))
                    }
                }
            } catch (error: Exception) {
                if (!closed) {
                    emit(
                        Event.CheckFinished(
                            null,
                            error.message ?: "network error",
                            manual,
                        ),
                    )
                }
            }
        }, "openvrcardboard-update-check").apply { isDaemon = true }.start()
    }

    private fun updatesDir(): File =
        File(appContext.filesDir, "updates").apply { mkdirs() }

    fun downloadAndInstall(release: AppUpdate.Release) {
        val asset = release.apk ?: run {
            emit(Event.DownloadFailed(release.version, "release has no Android APK"))
            return
        }
        if (closed) return
        emit(Event.Downloading(release.version))
        Thread({
            val directory = updatesDir()
            val safeVersion = release.version.replace(Regex("[^0-9A-Za-z._-]"), "_")
            val target = File(directory, "OpenVR-Cardboard-$safeVersion-android.apk")
            val partial = File(directory, target.name + ".part")
            try {
                if (asset.sizeBytes > MAX_UPDATE_BYTES) {
                    throw IOException("APK is larger than the allowed size")
                }
                // Drop older downloads before writing the new one.
                directory.listFiles()?.forEach { old ->
                    if (old.isFile && old.name != target.name && old.name != partial.name) {
                        old.delete()
                    }
                }
                val request = Request.Builder()
                    .url(asset.downloadUrl)
                    .header("User-Agent", AppUpdate.USER_AGENT)
                    .build()
                val call = http.newCall(request)
                downloadCall = call
                call.execute().use { response ->
                    if (!response.isSuccessful) {
                        throw IOException("download returned HTTP ${response.code}")
                    }
                    val body = response.body
                    val total = if (body.contentLength() > 0) {
                        body.contentLength()
                    } else {
                        asset.sizeBytes
                    }
                    if (total > MAX_UPDATE_BYTES) {
                        throw IOException("APK is larger than the allowed size")
                    }
                    val digest = MessageDigest.getInstance("SHA-256")
                    var readTotal = 0L
                    var lastReported = 0L
                    FileOutputStream(partial).use { output ->
                        body.byteStream().use { input ->
                            val buffer = ByteArray(64 * 1024)
                            while (true) {
                                val read = input.read(buffer)
                                if (read < 0) break
                                readTotal += read
                                if (readTotal > MAX_UPDATE_BYTES) {
                                    throw IOException("APK is larger than the allowed size")
                                }
                                output.write(buffer, 0, read)
                                digest.update(buffer, 0, read)
                                if (readTotal - lastReported >= 128 * 1024) {
                                    lastReported = readTotal
                                    emit(Event.DownloadProgress(release.version, readTotal, total))
                                }
                            }
                        }
                    }
                    emit(Event.DownloadProgress(release.version, readTotal, total))
                    if (asset.sizeBytes > 0 && readTotal != asset.sizeBytes) {
                        throw IOException(
                            "downloaded ${readTotal} bytes, expected ${asset.sizeBytes}",
                        )
                    }
                    val actualDigest = digest.digest().joinToString("") { byte ->
                        String.format(Locale.ROOT, "%02x", byte.toInt() and 0xFF)
                    }
                    if (asset.sha256 != null &&
                        !MessageDigest.isEqual(
                            actualDigest.toByteArray(Charsets.UTF_8),
                            asset.sha256.toByteArray(Charsets.UTF_8),
                        )
                    ) {
                        throw IOException("downloaded APK failed checksum verification")
                    }
                }
                if (target.exists()) target.delete()
                if (!partial.renameTo(target)) {
                    throw IOException("could not finalize the downloaded APK")
                }
                emit(Event.ReadyToInstall(release, target))
            } catch (error: Exception) {
                try {
                    partial.delete()
                } catch (_: Exception) {
                }
                if (!closed) {
                    emit(
                        Event.DownloadFailed(
                            release.version,
                            error.message ?: "download failed",
                        ),
                    )
                }
            }
        }, "openvrcardboard-update-download").apply { isDaemon = true }.start()
    }

    fun canInstallPackages(): Boolean {
        return try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                appContext.packageManager.canRequestPackageInstalls()
            } else {
                true
            }
        } catch (_: Exception) {
            false
        }
    }

    fun install(apk: File, version: String) {
        activeInstallVersion = version
        if (!apk.isFile) {
            emit(Event.InstallFailed(version, "downloaded APK is missing"))
            return
        }
        if (!canInstallPackages()) {
            emit(Event.PermissionRequired(version, apk))
            return
        }
        Thread({
            val installer = appContext.packageManager.packageInstaller
            var sessionId = -1
            var committed = false
            try {
                val params = PackageInstaller.SessionParams(
                    PackageInstaller.SessionParams.MODE_FULL_INSTALL,
                )
                params.setSize(apk.length())
                params.setInstallReason(PackageManager.INSTALL_REASON_USER)
                val sizeBytes = apk.length()
                if (sizeBytes <= 0L) throw IOException("downloaded APK is empty")
                sessionId = installer.createSession(params)
                val session = installer.openSession(sessionId)
                try {
                    session.openWrite("base.apk", 0L, sizeBytes).use { output ->
                        apk.inputStream().use { input ->
                            input.copyTo(output, 64 * 1024)
                        }
                        session.fsync(output)
                    }
                    val flags =
                        PendingIntent.FLAG_UPDATE_CURRENT or
                            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                                PendingIntent.FLAG_MUTABLE
                            } else {
                                0
                            }
                    val statusIntent = Intent(ACTION_INSTALL_STATUS)
                        .setPackage(appContext.packageName)
                    val pending = PendingIntent.getBroadcast(
                        appContext,
                        0,
                        statusIntent,
                        flags,
                    )
                    session.commit(pending.intentSender)
                    committed = true
                } finally {
                    try {
                        session.close()
                    } catch (_: Exception) {
                    }
                }
                emit(Event.InstallStarted(version))
            } catch (error: Exception) {
                if (!committed && sessionId >= 0) {
                    try {
                        installer.abandonSession(sessionId)
                    } catch (_: Exception) {
                    }
                }
                Log.w(TAG, "could not start APK install session: ${error.message ?: error}")
                emit(Event.InstallFailed(version, error.message ?: "could not start installer"))
            }
        }, "openvrcardboard-update-install").apply { isDaemon = true }.start()
    }

    fun handleInstallStatus(status: Int, message: String) {
        val version = activeInstallVersion
        when (status) {
            PackageInstaller.STATUS_PENDING_USER_ACTION -> {
                emit(Event.InstallPendingConfirmation(version))
            }
            PackageInstaller.STATUS_SUCCESS -> {
                emit(Event.InstallSucceeded(version))
            }
            PackageInstaller.STATUS_FAILURE_ABORTED -> {
                emit(Event.InstallFailed(version, "installation cancelled"))
            }
            else -> {
                val detail = message.trim().ifEmpty { "installer rejected the update" }
                emit(Event.InstallFailed(version, detail))
            }
        }
    }
}
