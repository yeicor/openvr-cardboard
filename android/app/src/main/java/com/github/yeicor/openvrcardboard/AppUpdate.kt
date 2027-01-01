package com.github.yeicor.openvrcardboard

import org.json.JSONObject
import java.io.File
import java.io.InputStream
import java.security.MessageDigest
import java.util.Locale

/**
 * Pure release/version helpers for the in-app Android updater.
 *
 * The app is distributed as a GitHub release APK instead of through an app
 * store, so it checks the repository's latest release itself, downloads the
 * matching APK and hands it to Android's package installer. Keeping parsing,
 * version ordering and digest checks free of Android framework calls lets the
 * JVM unit tests cover them directly.
 */
internal object AppUpdate {
    const val RELEASES_LATEST_URL =
        "https://api.github.com/repos/yeicor/openvr-cardboard/releases/latest"
    const val USER_AGENT = "OpenVR-Cardboard-Android-Updater"
    const val ASSET_SUFFIX = "-android.apk"
    private const val GITHUB_HOST = "github.com"
    private const val GITHUB_CONTENT_SUFFIX = ".githubusercontent.com"

    data class Asset(
        val name: String,
        val downloadUrl: String,
        val sizeBytes: Long,
        val sha256: String?,
    )

    data class Release(
        val tagName: String,
        val version: String,
        val htmlUrl: String,
        val notes: String,
        val apk: Asset?,
    )

    /** Strip a leading tag prefix such as ``v`` and surrounding whitespace. */
    fun normalizeVersion(value: String): String =
        value.trim().removePrefix("v").removePrefix("V").trim()

    private data class ParsedVersion(
        val numbers: List<Long>,
        val prerelease: List<String>,
    )

    private fun parseVersion(value: String): ParsedVersion {
        val normalized = normalizeVersion(value)
        val withoutBuild = normalized.substringBefore('+')
        val core = withoutBuild.substringBefore('-')
        val prereleaseText = withoutBuild.substringAfter('-', "")
        val numbers = core.split('.').map { raw ->
            val digits = raw.takeWhile { it.isDigit() }
            digits.toLongOrNull() ?: 0L
        }
        val prerelease = if (prereleaseText.isEmpty()) {
            emptyList()
        } else {
            prereleaseText.split('.').map { it.lowercase(Locale.ROOT) }
        }
        return ParsedVersion(numbers, prerelease)
    }

    private fun comparePrerelease(left: List<String>, right: List<String>): Int {
        if (left.isEmpty() && right.isEmpty()) return 0
        // A final release sorts after any prerelease of the same version.
        if (left.isEmpty()) return 1
        if (right.isEmpty()) return -1
        val length = maxOf(left.size, right.size)
        for (index in 0 until length) {
            val a = left.getOrNull(index) ?: return -1
            val b = right.getOrNull(index) ?: return 1
            val aNumber = a.toLongOrNull()
            val bNumber = b.toLongOrNull()
            val result = when {
                aNumber != null && bNumber != null -> aNumber.compareTo(bNumber)
                aNumber != null -> -1
                bNumber != null -> 1
                else -> a.compareTo(b)
            }
            if (result != 0) return result
        }
        return 0
    }

    /** Compare dotted numeric versions, accepting optional leading ``v`` tags. */
    fun compareVersions(left: String, right: String): Int {
        val a = parseVersion(left)
        val b = parseVersion(right)
        val length = maxOf(a.numbers.size, b.numbers.size)
        for (index in 0 until length) {
            val av = a.numbers.getOrNull(index) ?: 0L
            val bv = b.numbers.getOrNull(index) ?: 0L
            val result = av.compareTo(bv)
            if (result != 0) return result
        }
        return comparePrerelease(a.prerelease, b.prerelease)
    }

    fun isNewer(current: String, latest: String): Boolean =
        compareVersions(latest, current) > 0

    private fun isAllowedDownloadUrl(value: String): Boolean {
        val trimmed = value.trim()
        if (!trimmed.startsWith("https://", ignoreCase = true)) return false
        val authority = trimmed.substringAfter("https://", "").substringBefore('/')
        val host = authority.substringBefore('@').substringBefore(':')
            .lowercase(Locale.ROOT)
        if (host.isEmpty()) return false
        return host == GITHUB_HOST || host.endsWith(GITHUB_CONTENT_SUFFIX)
    }

    private fun parseDigest(raw: String): String? {
        val value = raw.trim()
        if (!value.startsWith("sha256:", ignoreCase = true)) return null
        val hex = value.substringAfter(':').trim().lowercase(Locale.ROOT)
        if (hex.length != 64 || hex.any { it !in '0'..'9' && it !in 'a'..'f' }) {
            return null
        }
        return hex
    }

    /** Parse GitHub's release JSON and select the Android APK asset. */
    fun parseRelease(json: String): Release? {
        return try {
            val root = JSONObject(json)
            if (root.optBoolean("draft", false) ||
                root.optBoolean("prerelease", false)
            ) {
                return null
            }
            val tag = root.optString("tag_name").trim()
            val version = normalizeVersion(tag)
            if (tag.isEmpty() || version.isEmpty()) return null
            val expectedName = "OpenVR-Cardboard-$version$ASSET_SUFFIX"
            var selected: Asset? = null
            val assets = root.optJSONArray("assets")
            if (assets != null) {
                for (index in 0 until assets.length()) {
                    val item = assets.optJSONObject(index) ?: continue
                    val name = item.optString("name").trim()
                    if (!name.endsWith(ASSET_SUFFIX)) continue
                    if (!name.startsWith("OpenVR-Cardboard-")) continue
                    val url = item.optString("browser_download_url").trim()
                    if (!isAllowedDownloadUrl(url)) continue
                    val size = item.optLong("size", 0L).coerceAtLeast(0L)
                    val digest = parseDigest(item.optString("digest"))
                    val candidate = Asset(name, url, size, digest)
                    if (name == expectedName) {
                        selected = candidate
                        break
                    }
                    if (selected == null) selected = candidate
                }
            }
            Release(
                tagName = tag,
                version = version,
                htmlUrl = root.optString("html_url").trim(),
                notes = root.optString("body").orEmpty(),
                apk = selected,
            )
        } catch (_: Exception) {
            null
        }
    }

    fun sha256Hex(bytes: ByteArray): String {
        val digest = MessageDigest.getInstance("SHA-256").digest(bytes)
        return digest.joinToString("") { byte ->
            String.format(Locale.ROOT, "%02x", byte.toInt() and 0xFF)
        }
    }

    fun sha256Hex(stream: InputStream): String {
        val digest = MessageDigest.getInstance("SHA-256")
        val buffer = ByteArray(64 * 1024)
        while (true) {
            val read = stream.read(buffer)
            if (read < 0) break
            digest.update(buffer, 0, read)
        }
        return digest.digest().joinToString("") { byte ->
            String.format(Locale.ROOT, "%02x", byte.toInt() and 0xFF)
        }
    }

    fun sha256Hex(file: File): String {
        return file.inputStream().use { sha256Hex(it) }
    }

    fun verifySha256(file: File, expectedHex: String): Boolean {
        val expected = expectedHex.trim().lowercase(Locale.ROOT)
        if (expected.length != 64) return false
        return try {
            val actual = sha256Hex(file)
            MessageDigest.isEqual(
                actual.toByteArray(Charsets.UTF_8),
                expected.toByteArray(Charsets.UTF_8),
            )
        } catch (_: Exception) {
            false
        }
    }
}
