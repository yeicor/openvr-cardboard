package com.github.yeicor.openvrcardboard

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.util.Locale

/** Verifies the pure release parsing and version logic behind self-updates. */
class AppUpdateTest {
    @Test
    fun comparesVersionsNumericallyAndHandlesTagsAndPrereleases() {
        assertTrue(AppUpdate.isNewer("1.3.1", "v1.4.0"))
        assertTrue(AppUpdate.isNewer("1.3.1", "1.3.2"))
        assertTrue(AppUpdate.isNewer("1.3.9", "1.3.10"))
        assertFalse(AppUpdate.isNewer("1.3.1", "1.3.1-rc1"))
        assertTrue(AppUpdate.isNewer("1.3.1-rc1", "1.3.1"))
        assertFalse(AppUpdate.isNewer("1.3.1", "v1.3.1"))
        assertFalse(AppUpdate.isNewer("1.3.1", "1.3.0"))
        assertEquals(0, AppUpdate.compareVersions("v1.3.1", "1.3.1"))
        assertEquals(
            AppUpdate.RELEASES_LATEST_URL,
            "https://api.github.com/repos/yeicor/openvr-cardboard/releases/latest",
        )
    }

    @Test
    fun parsesReleaseAndSelectsAndroidApkWithDigest() {
        val digest = "ab".repeat(32)
        val release = AppUpdate.parseRelease(
            """
            {
              "tag_name": "v1.4.0",
              "html_url": "https://github.com/yeicor/openvr-cardboard/releases/tag/v1.4.0",
              "body": "Notes",
              "draft": false,
              "prerelease": false,
              "assets": [
                {
                  "name": "OpenVR-Cardboard-1.4.0-linux-x86_64.tar.gz",
                  "browser_download_url": "https://github.com/yeicor/openvr-cardboard/releases/download/v1.4.0/linux.tar.gz",
                  "size": 10
                },
                {
                  "name": "OpenVR-Cardboard-1.4.0-android.apk",
                  "browser_download_url": "https://github.com/yeicor/openvr-cardboard/releases/download/v1.4.0/OpenVR-Cardboard-1.4.0-android.apk",
                  "size": 12345,
                  "digest": "sha256:$digest"
                }
              ]
            }
            """.trimIndent(),
        )
        assertNotNull(release)
        assertEquals("1.4.0", release!!.version)
        assertEquals("v1.4.0", release.tagName)
        assertNotNull(release.apk)
        assertEquals(12345L, release.apk!!.sizeBytes)
        assertEquals(digest, release.apk!!.sha256)
    }

    @Test
    fun ignoresPrereleaseDraftsAndInsecureAssetUrls() {
        assertNull(
            AppUpdate.parseRelease(
                """{"tag_name":"v2.0.0","draft":false,"prerelease":true,"assets":[]}""",
            ),
        )
        assertNull(
            AppUpdate.parseRelease(
                """{"tag_name":"v2.0.0","draft":true,"assets":[]}""",
            ),
        )
        val release = AppUpdate.parseRelease(
            """
            {
              "tag_name": "v2.0.0",
              "assets": [
                {
                  "name": "OpenVR-Cardboard-2.0.0-android.apk",
                  "browser_download_url": "http://example.com/app.apk",
                  "size": 100
                }
              ]
            }
            """.trimIndent(),
        )
        assertNotNull(release)
        assertNull(release!!.apk)
    }

    @Test
    fun verifiesDownloadedFileSha256() {
        val file = File.createTempFile("ovrc-update", ".apk")
        try {
            file.writeBytes("signed update payload".toByteArray())
            val digest = AppUpdate.sha256Hex(file)
            assertEquals(64, digest.length)
            assertEquals(64, AppUpdate.sha256Hex("signed update payload".toByteArray()).length)
            assertTrue(AppUpdate.verifySha256(file, digest.uppercase(Locale.ROOT)))
            assertFalse(AppUpdate.verifySha256(file, "00".repeat(32)))
            assertFalse(AppUpdate.verifySha256(file, "not-a-digest"))
        } finally {
            file.delete()
        }
    }
}
