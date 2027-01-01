package com.github.yeicor.openvrcardboard

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.net.ServerSocket
import java.net.Socket
import java.util.concurrent.atomic.AtomicReference

/** Discovery and control-protocol framing tests against local fake desktops. */
class DiscoveryTest {
    private val desktopId = "desktop-abcd"
    private val phoneId = "phone-1234"
    private val code = "123456"
    private val nonce = "00112233445566778899aabbccddeeff"
    private val nonce2 = "ffeeddccbbaa99887766554433221100"
    private val token = "secret-token-value"
    private val cipher = "5a96d0f125f91eef8fca45318890450fa541"
    private val proof =
        "00986bc712877dff25ae7f094d6a2836895a3dd3671fd295fd61fd1bebc338a7"
    private val confirmation =
        "3898087c3b32f3eabc33898a656c00f30417aacf3e3bc0b0dc24b63fc270a501"
    private val authProof =
        "9f132f62bfcbf48b368373d9afbe91205dbe604e3e67da0007009bee0e5aba21"

    private fun desktopInfo(paired: Boolean = false): JSONObject =
        JSONObject()
            .put("type", "desktop_info")
            .put("protocol", 2)
            .put("desktop_id", desktopId)
            .put("desktop_name", "Desk")
            .put("control_port", 39103)
            .put("imu_port", 39101)
            .put("video_port", 8765)
            .put("camera_port", 8766)
            .put("paired", paired)

    private fun tcpServer(handler: (Socket) -> Unit): Pair<ServerSocket, Thread> {
        val server = ServerSocket(0)
        val thread = Thread {
            try {
                server.accept().use { socket ->
                    socket.soTimeout = 3000
                    handler(socket)
                }
            } catch (_: Exception) {
            } finally {
                try {
                    server.close()
                } catch (_: Exception) {
                }
            }
        }
        thread.isDaemon = true
        thread.start()
        return server to thread
    }

    @Test
    fun parseDesktopInfoAcceptsDesktopAndControlResponses() {
        val parsed = DesktopDiscovery.parseDesktopInfo(
            desktopInfo(paired = true),
            "192.168.1.10",
            DesktopDiscovery.TRANSPORT_LAN,
            null,
        )
        assertNotNull(parsed)
        assertEquals(desktopId, parsed!!.desktopId)
        assertEquals("Desk", parsed.desktopName)
        assertEquals("192.168.1.10", parsed.host)
        assertEquals(39103, parsed.controlPort)
        assertEquals(39101, parsed.imuPort)
        assertEquals(8765, parsed.videoPort)
        assertEquals(8766, parsed.cameraPort)
        assertEquals(DesktopDiscovery.TRANSPORT_LAN, parsed.transport)
        assertTrue(parsed.paired)

        for (type in listOf("auth_ok", "pair_ok", "pair_required", "pair_response")) {
            val response = desktopInfo().put("type", type)
            val info = DesktopDiscovery.parseDesktopInfo(
                response,
                "127.0.0.1",
                DesktopDiscovery.TRANSPORT_USB,
                null,
            )
            assertNotNull("expected $type to parse", info)
            assertEquals(DesktopDiscovery.TRANSPORT_USB, info!!.transport)
        }
    }

    @Test
    fun parseDesktopInfoRejectsWrongMessagesAndUsesFallbacks() {
        assertNull(
            DesktopDiscovery.parseDesktopInfo(
                desktopInfo().put("type", "error"),
                "127.0.0.1",
                DesktopDiscovery.TRANSPORT_USB,
                null,
            ),
        )
        assertNull(
            DesktopDiscovery.parseDesktopInfo(
                desktopInfo().put("protocol", 1),
                "127.0.0.1",
                DesktopDiscovery.TRANSPORT_USB,
                null,
            ),
        )
        assertNull(
            DesktopDiscovery.parseDesktopInfo(
                JSONObject().put("type", "desktop_info"),
                "127.0.0.1",
                DesktopDiscovery.TRANSPORT_USB,
                null,
            ),
        )

        val fallback = DesktopInfo(
            desktopId = desktopId,
            desktopName = "Fallback Desk",
            host = "127.0.0.1",
            controlPort = 39103,
            imuPort = 39101,
            videoPort = 8765,
            cameraPort = 8766,
            transport = DesktopDiscovery.TRANSPORT_USB,
            paired = true,
        )
        val sparse = JSONObject()
            .put("type", "auth_ok")
            .put("desktop_id", desktopId)
            .put("control_port", 0)
            .put("imu_port", -1)
            .put("video_port", 70000)
            .put("camera_port", 9876)
        val parsed = DesktopDiscovery.parseDesktopInfo(
            sparse,
            "127.0.0.1",
            DesktopDiscovery.TRANSPORT_USB,
            fallback,
        )
        assertNotNull(parsed)
        assertEquals("Fallback Desk", parsed!!.desktopName)
        assertEquals(39103, parsed.controlPort)
        assertEquals(39101, parsed.imuPort)
        assertEquals(8765, parsed.videoPort)
        assertEquals(9876, parsed.cameraPort)
        assertTrue(parsed.paired)
    }

    @Test
    fun jsonLineFramingRoundTripsAndRejectsMalformedInput() {
        val output = ByteArrayOutputStream()
        DesktopDiscovery.writeJsonLine(output, JSONObject().put("type", "discover"))
        DesktopDiscovery.writeJsonLine(output, JSONObject().put("type", "auth"))
        val input = ByteArrayInputStream(output.toByteArray())
        val first = DesktopDiscovery.readJsonLine(input)
        val second = DesktopDiscovery.readJsonLine(input)
        assertEquals("discover", first?.optString("type"))
        assertEquals("auth", second?.optString("type"))
        assertEquals(null, DesktopDiscovery.readJsonLine(input))

        assertNull(
            DesktopDiscovery.readJsonLine(
                ByteArrayInputStream("{not json}\n".toByteArray()),
            ),
        )
        assertNull(
            DesktopDiscovery.readJsonLine(
                ByteArrayInputStream("{\"type\":\"x\"}".toByteArray()),
            ),
        )
        assertNull(
            DesktopDiscovery.readJsonLine(
                ByteArrayInputStream("x".repeat(20).toByteArray()),
                maxBytes = 10,
            ),
        )
    }

    @Test
    fun jsonLineFramingAcceptsExactLimitAndRejectsOverlong() {
        val line = "{\"type\":\"x\"}"
        val limit = line.toByteArray(Charsets.UTF_8).size
        val exact = DesktopDiscovery.readJsonLine(
            ByteArrayInputStream((line + "\n").toByteArray()),
            maxBytes = limit,
        )
        assertEquals("x", exact?.optString("type"))
        assertNull(
            DesktopDiscovery.readJsonLine(
                ByteArrayInputStream((line + " \n").toByteArray()),
                maxBytes = limit,
            ),
        )
        assertNull(
            DesktopDiscovery.readJsonLine(
                ByteArrayInputStream(line.toByteArray()),
                maxBytes = limit,
            ),
        )
        val reader = DesktopDiscovery.JsonLineReader(
            ByteArrayInputStream((line + "\n").toByteArray()),
        )
        assertEquals("x", reader.readLine(maxBytes = limit)?.optString("type"))
        val overlong = DesktopDiscovery.JsonLineReader(
            ByteArrayInputStream((line + " \n").toByteArray()),
        )
        assertNull(overlong.readLine(maxBytes = limit))
    }

    @Test
    fun probeLoopbackDiscoversDesktopOverTcp() {
        val seenRequest = AtomicReference<JSONObject>()
        val (server, thread) = tcpServer { socket ->
            val request = DesktopDiscovery.readJsonLine(socket.getInputStream())
            seenRequest.set(request)
            DesktopDiscovery.writeJsonLine(
                socket.getOutputStream(),
                desktopInfo(paired = false),
            )
        }
        val info = DesktopDiscovery.probeLoopback(
            phoneId,
            server.localPort,
            timeoutMs = 2000,
        )
        thread.join(2000)
        assertEquals("discover", seenRequest.get()?.optString("type"))
        assertEquals(phoneId, seenRequest.get()?.optString("phone_id"))
        assertNotNull(info)
        assertEquals(desktopId, info!!.desktopId)
        assertEquals("127.0.0.1", info.host)
        assertEquals(DesktopDiscovery.TRANSPORT_USB, info.transport)
        assertEquals(39103, info.controlPort)
    }

    @Test
    fun probeHostDiscoversDesktopOverLanTransport() {
        val seenRequest = AtomicReference<JSONObject>()
        val (server, thread) = tcpServer { socket ->
            val request = DesktopDiscovery.readJsonLine(socket.getInputStream())
            seenRequest.set(request)
            DesktopDiscovery.writeJsonLine(
                socket.getOutputStream(),
                desktopInfo(paired = false),
            )
        }
        val info = DesktopDiscovery.probeHost(
            phoneId,
            "127.0.0.1",
            server.localPort,
            timeoutMs = 2000,
        )
        thread.join(2000)
        assertEquals("discover", seenRequest.get()?.optString("type"))
        assertEquals(phoneId, seenRequest.get()?.optString("phone_id"))
        assertNotNull(info)
        assertEquals(desktopId, info!!.desktopId)
        assertEquals("127.0.0.1", info.host)
        assertEquals(DesktopDiscovery.TRANSPORT_LAN, info.transport)
    }

    @Test
    fun probeLoopbackReturnsNullWhenNothingListens() {
        val probe = ServerSocket(0)
        val port = probe.localPort
        probe.close()
        assertNull(DesktopDiscovery.probeLoopback(phoneId, port, timeoutMs = 250))
    }

    @Test
    fun authenticateSendsProofAndParsesAuthOk() {
        val seen = AtomicReference<JSONObject>()
        val (server, thread) = tcpServer { socket ->
            val request = DesktopDiscovery.readJsonLine(socket.getInputStream())!!
            seen.set(request)
            val authenticatedNonce = request.optString("nonce")
            val expected = PairingProtocol.authProof(
                token,
                phoneId,
                desktopId,
                authenticatedNonce,
            )
            assertEquals(expected, request.optString("proof"))
            DesktopDiscovery.writeJsonLine(
                socket.getOutputStream(),
                desktopInfo(paired = true).put("type", "auth_ok"),
            )
        }
        val desktop = DesktopInfo(
            desktopId = desktopId,
            desktopName = "Desk",
            host = "127.0.0.1",
            controlPort = server.localPort,
            imuPort = 39101,
            videoPort = 8765,
            cameraPort = 8766,
            transport = DesktopDiscovery.TRANSPORT_USB,
            paired = true,
        )
        val result = DesktopControl.authenticate(desktop, phoneId, token)
        thread.join(2000)
        assertTrue(result is DesktopControl.AuthResult.Authenticated)
        val authenticated = result as DesktopControl.AuthResult.Authenticated
        assertEquals(token, authenticated.token)
        assertEquals(desktopId, authenticated.desktop.desktopId)
        assertTrue(authenticated.desktop.paired)
        assertEquals("auth", seen.get()?.optString("type"))
        assertEquals(desktopId, seen.get()?.optString("desktop_id"))
    }

    @Test
    fun authenticateReportsPairRequiredAndFailures() {
        val desktop = { port: Int ->
            DesktopInfo(
                desktopId = desktopId,
                desktopName = "Desk",
                host = "127.0.0.1",
                controlPort = port,
                imuPort = 39101,
                videoPort = 8765,
                cameraPort = 8766,
                transport = DesktopDiscovery.TRANSPORT_USB,
                paired = false,
            )
        }
        // Blank tokens never touch the network.
        val blank = DesktopControl.authenticate(desktop(1), phoneId, "")
        assertTrue(blank is DesktopControl.AuthResult.PairRequired)

        val (server, thread) = tcpServer { socket ->
            DesktopDiscovery.readJsonLine(socket.getInputStream())
            DesktopDiscovery.writeJsonLine(
                socket.getOutputStream(),
                JSONObject()
                    .put("type", "pair_required")
                    .put("protocol", 2)
                    .put("desktop_id", desktopId)
                    .put("desktop_name", "Desk"),
            )
        }
        val required = DesktopControl.authenticate(desktop(server.localPort), phoneId, "old")
        thread.join(2000)
        assertTrue(required is DesktopControl.AuthResult.PairRequired)

        val (closingServer, closingThread) = tcpServer { socket ->
            DesktopDiscovery.readJsonLine(socket.getInputStream())
            socket.close()
        }
        val failed = DesktopControl.authenticate(
            desktop(closingServer.localPort),
            phoneId,
            token,
        )
        closingThread.join(2000)
        assertTrue(failed is DesktopControl.AuthResult.Failed)
    }

    @Test
    fun pairCompletesCrossLanguageHandshake() {
        val seenConfirm = AtomicReference<String>()
        val (server, thread) = tcpServer { socket ->
            val request = DesktopDiscovery.readJsonLine(socket.getInputStream())!!
            assertEquals("pair_request", request.optString("type"))
            assertEquals(PairingProtocol.VERSION, request.optInt("protocol"))
            assertEquals(phoneId, request.optString("phone_id"))
            assertEquals("Test Phone", request.optString("phone_name"))
            assertEquals(desktopId, request.optString("desktop_id"))
            assertEquals(nonce, request.optString("nonce"))
            assertEquals(code, request.optString("code"))
            DesktopDiscovery.writeJsonLine(
                socket.getOutputStream(),
                JSONObject()
                    .put("type", "pair_response")
                    .put("protocol", 2)
                    .put("desktop_id", desktopId)
                    .put("desktop_name", "Desk")
                    .put("nonce", nonce2)
                    .put("token", cipher)
                    .put("proof", proof),
            )
            val confirm = DesktopDiscovery.readJsonLine(socket.getInputStream())!!
            seenConfirm.set(confirm.optString("proof"))
            DesktopDiscovery.writeJsonLine(
                socket.getOutputStream(),
                desktopInfo(paired = true).put("type", "pair_ok"),
            )
        }
        val desktop = DesktopInfo(
            desktopId = desktopId,
            desktopName = "Desk",
            host = "127.0.0.1",
            controlPort = server.localPort,
            imuPort = 39101,
            videoPort = 8765,
            cameraPort = 8766,
            transport = DesktopDiscovery.TRANSPORT_USB,
            paired = false,
        )
        val result = DesktopControl.pair(
            desktop,
            phoneId,
            "Test Phone",
            code,
            nonce,
        )
        thread.join(2000)
        assertTrue(result is DesktopControl.PairResult.Success)
        val success = result as DesktopControl.PairResult.Success
        assertEquals(token, success.token)
        assertEquals(desktopId, success.desktop.desktopId)
        assertTrue(success.desktop.paired)
        assertEquals(confirmation, seenConfirm.get())
    }

    @Test
    fun pairReportsDeniedIdentityChangeAndBadProof() {
        val desktop = { port: Int ->
            DesktopInfo(
                desktopId = desktopId,
                desktopName = "Desk",
                host = "127.0.0.1",
                controlPort = port,
                imuPort = 39101,
                videoPort = 8765,
                cameraPort = 8766,
                transport = DesktopDiscovery.TRANSPORT_USB,
                paired = false,
            )
        }
        val (denyServer, denyThread) = tcpServer { socket ->
            DesktopDiscovery.readJsonLine(socket.getInputStream())
            DesktopDiscovery.writeJsonLine(
                socket.getOutputStream(),
                JSONObject().put("type", "pair_denied").put("message", "no"),
            )
        }
        val denied = DesktopControl.pair(
            desktop(denyServer.localPort),
            phoneId,
            "Test Phone",
            code,
            nonce,
        )
        denyThread.join(2000)
        assertTrue(denied is DesktopControl.PairResult.Denied)

        val (changedServer, changedThread) = tcpServer { socket ->
            DesktopDiscovery.readJsonLine(socket.getInputStream())
            DesktopDiscovery.writeJsonLine(
                socket.getOutputStream(),
                JSONObject()
                    .put("type", "pair_response")
                    .put("protocol", 2)
                    .put("desktop_id", "other-desktop")
                    .put("desktop_name", "Impostor")
                    .put("nonce", nonce2)
                    .put("token", cipher)
                    .put("proof", proof),
            )
        }
        val changed = DesktopControl.pair(
            desktop(changedServer.localPort),
            phoneId,
            "Test Phone",
            code,
            nonce,
        )
        changedThread.join(2000)
        assertTrue(changed is DesktopControl.PairResult.Failed)
        assertTrue(
            (changed as DesktopControl.PairResult.Failed).message.contains("identity"),
        )

        val (badServer, badThread) = tcpServer { socket ->
            DesktopDiscovery.readJsonLine(socket.getInputStream())
            DesktopDiscovery.writeJsonLine(
                socket.getOutputStream(),
                JSONObject()
                    .put("type", "pair_response")
                    .put("protocol", 2)
                    .put("desktop_id", desktopId)
                    .put("desktop_name", "Desk")
                    .put("nonce", nonce2)
                    .put("token", cipher)
                    .put("proof", "00".repeat(32)),
            )
            // The phone closes without confirming after a bad proof.
            assertEquals(null, DesktopDiscovery.readJsonLine(socket.getInputStream()))
        }
        val bad = DesktopControl.pair(
            desktop(badServer.localPort),
            phoneId,
            "Test Phone",
            code,
            nonce,
        )
        badThread.join(2000)
        assertTrue(bad is DesktopControl.PairResult.Failed)
        assertTrue(
            (bad as DesktopControl.PairResult.Failed).message.contains("confirmation"),
        )
    }

    @Test
    fun pairReportsBusyDesktopAsRetryableFailure() {
        val (server, thread) = tcpServer { socket ->
            DesktopDiscovery.readJsonLine(socket.getInputStream())
            DesktopDiscovery.writeJsonLine(
                socket.getOutputStream(),
                JSONObject()
                    .put("type", "pair_busy")
                    .put("message", "another pairing is in progress"),
            )
        }
        val desktop = DesktopInfo(
            desktopId = desktopId,
            desktopName = "Desk",
            host = "127.0.0.1",
            controlPort = server.localPort,
            imuPort = 39101,
            videoPort = 8765,
            cameraPort = 8766,
            transport = DesktopDiscovery.TRANSPORT_USB,
            paired = false,
        )
        val result = DesktopControl.pair(
            desktop,
            phoneId,
            "Test Phone",
            code,
            nonce,
        )
        thread.join(2000)
        assertTrue(result is DesktopControl.PairResult.Failed)
        assertTrue((result as DesktopControl.PairResult.Failed).message.contains("pairing"))
    }


    @Test
    fun pairApprovalTimeoutOutlastsDesktopApprovalWindow() {
        assertTrue(DesktopControl.PAIR_APPROVAL_TIMEOUT_MS > 180_000)
        assertTrue(DesktopControl.PAIR_APPROVAL_TIMEOUT_MS <= 200_000)
    }

    @Test
    fun nsdTxtNormalizesKeysAndTrimsPadding() {
        val attributes = mapOf(
            "Desktop_ID" to " desktop-1\u0000".toByteArray(Charsets.UTF_8),
            "  " to "ignored".toByteArray(Charsets.UTF_8),
            "desktop_name" to "  Studio PC  ".toByteArray(Charsets.UTF_8),
        )
        assertEquals(
            mapOf(
                "desktop_id" to "desktop-1",
                "desktop_name" to "Studio PC",
            ),
            DesktopDiscovery.nsdTxt(attributes),
        )
    }

    @Test
    fun desktopInfoFromNsdUsesTxtAndSrvFallbacks() {
        val attributes = mapOf(
            "desktop_id" to "desk-1234".toByteArray(Charsets.UTF_8),
            "desktop_name" to "Studio PC".toByteArray(Charsets.UTF_8),
            "protocol" to "2".toByteArray(Charsets.UTF_8),
            "control_port" to "40000".toByteArray(Charsets.UTF_8),
            "imu_port" to "40001".toByteArray(Charsets.UTF_8),
            "video_port" to "40002".toByteArray(Charsets.UTF_8),
            "camera_port" to "40003".toByteArray(Charsets.UTF_8),
        )
        val info = DesktopDiscovery.desktopInfoFromNsd(
            "192.168.1.50",
            39103,
            "Other Name (abcdef)",
            attributes,
        )
        assertNotNull(info)
        assertEquals("desk-1234", info!!.desktopId)
        assertEquals("Studio PC", info.desktopName)
        assertEquals("192.168.1.50", info.host)
        assertEquals(40000, info.controlPort)
        assertEquals(40001, info.imuPort)
        assertEquals(40002, info.videoPort)
        assertEquals(40003, info.cameraPort)
        assertEquals(DesktopDiscovery.TRANSPORT_LAN, info.transport)
        assertEquals(false, info.paired)

        val fallback = DesktopDiscovery.desktopInfoFromNsd(
            "192.168.1.51",
            45000,
            "Studio PC (abcdef)",
            mapOf(
                "DESKTOP_ID" to "desk-5678".toByteArray(Charsets.UTF_8),
                "control_port" to "70000".toByteArray(Charsets.UTF_8),
                "imu_port" to "0".toByteArray(Charsets.UTF_8),
                "video_port" to "-5".toByteArray(Charsets.UTF_8),
                "camera_port" to "99999".toByteArray(Charsets.UTF_8),
            ),
        )
        assertNotNull(fallback)
        assertEquals("Studio PC", fallback!!.desktopName)
        assertEquals(45000, fallback.controlPort)
        assertEquals(39101, fallback.imuPort)
        assertEquals(8765, fallback.videoPort)
        assertEquals(8766, fallback.cameraPort)

        val noSrvPort = DesktopDiscovery.desktopInfoFromNsd(
            "192.168.1.52",
            0,
            "Desk",
            mapOf("desktop_id" to "desk-9".toByteArray(Charsets.UTF_8)),
        )
        assertNotNull(noSrvPort)
        assertEquals(PairingProtocol.DEFAULT_CONTROL_PORT, noSrvPort!!.controlPort)
        assertEquals("Desk", noSrvPort.desktopName)

        val loopback = DesktopDiscovery.desktopInfoFromNsd(
            "127.0.0.1",
            39103,
            "Desk (abcdef)",
            mapOf("desktop_id" to "desk-loop".toByteArray(Charsets.UTF_8)),
            DesktopDiscovery.TRANSPORT_LAN,
        )
        assertNotNull(loopback)
        assertEquals(DesktopDiscovery.TRANSPORT_USB, loopback!!.transport)
    }

    @Test
    fun desktopInfoFromNsdRejectsMissingIdentityAndBadProtocol() {
        val id = mapOf("desktop_id" to "desk-1".toByteArray(Charsets.UTF_8))
        assertNull(DesktopDiscovery.desktopInfoFromNsd("", 39103, "Desk", id))
        assertNull(DesktopDiscovery.desktopInfoFromNsd("   ", 39103, "Desk", id))
        assertNull(
            DesktopDiscovery.desktopInfoFromNsd(
                "192.168.1.50",
                39103,
                "Desk",
                mapOf("desktop_name" to "Desk".toByteArray(Charsets.UTF_8)),
            ),
        )
        assertNull(
            DesktopDiscovery.desktopInfoFromNsd(
                "192.168.1.50",
                39103,
                "Desk",
                id + ("protocol" to "1".toByteArray(Charsets.UTF_8)),
            ),
        )
        assertNull(
            DesktopDiscovery.desktopInfoFromNsd(
                "192.168.1.50",
                39103,
                "Desk",
                id + ("protocol" to "not-a-number".toByteArray(Charsets.UTF_8)),
            ),
        )
        assertNotNull(
            DesktopDiscovery.desktopInfoFromNsd(
                "192.168.1.50",
                39103,
                "Desk",
                id + ("protocol" to " 2 ".toByteArray(Charsets.UTF_8)),
            ),
        )
    }

    @Test
    fun transportLabelsAndNormalizationKeepOnlyLoopbackOnUsb() {
        assertEquals("USB", DesktopDiscovery.transportLabel(DesktopDiscovery.TRANSPORT_USB))
        assertEquals(
            "Wi\u2011Fi/LAN",
            DesktopDiscovery.transportLabel(DesktopDiscovery.TRANSPORT_LAN),
        )
        assertEquals("", DesktopDiscovery.transportLabel(""))
        assertEquals(
            DesktopDiscovery.TRANSPORT_USB,
            DesktopDiscovery.effectiveTransport("127.0.0.1"),
        )
        assertEquals(
            DesktopDiscovery.TRANSPORT_USB,
            DesktopDiscovery.effectiveTransport("localhost:39103", ""),
        )
        assertEquals(
            DesktopDiscovery.TRANSPORT_USB,
            DesktopDiscovery.effectiveTransport("[::1]:39103"),
        )
        assertEquals(
            DesktopDiscovery.TRANSPORT_LAN,
            DesktopDiscovery.effectiveTransport("192.168.1.20", "usb"),
        )
        assertEquals(
            DesktopDiscovery.TRANSPORT_LAN,
            DesktopDiscovery.effectiveTransport("192.168.1.20:5555", "usb"),
        )
        assertEquals(
            DesktopDiscovery.TRANSPORT_LAN,
            DesktopDiscovery.effectiveTransport("desk.local", "usb"),
        )
    }

    private class Object
}
