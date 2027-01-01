package com.github.yeicor.openvrcardboard

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream

/** Desktop address normalization and buffered JSON line framing. */
class EndpointTest {
    @Test
    fun parsesHostPortAndUrlForms() {
        val host = DesktopEndpoint.parse("192.168.1.20", 39103, "/camera")
        assertEquals("192.168.1.20", host.host)
        assertEquals(39103, host.port)
        assertEquals("/camera", host.path)
        assertEquals(false, host.secure)
        assertEquals("192.168.1.20:39103", host.address)

        val explicit = DesktopEndpoint.parse("desk.local:9000", 39103, "/video")
        assertEquals("desk.local", explicit.host)
        assertEquals(9000, explicit.port)
        assertEquals("/video", explicit.path)
        assertEquals("ws://desk.local:9000/video?token=a%2Bb", DesktopEndpoint.webSocketUrl("desk.local:9000", 39103, "/video", "a+b"))

        val secure = DesktopEndpoint.parse("wss://desk.example/stream?x=1", 8765)
        assertEquals("desk.example", secure.host)
        assertEquals(8765, secure.port)
        assertTrue(secure.secure)
        assertEquals("/stream", secure.path)
        assertEquals("x=1", secure.query)
        assertEquals(
            "wss://desk.example:8765/stream?x=1&token=t",
            DesktopEndpoint.webSocketUrl("wss://desk.example/stream?x=1", 8765, "/video", "t"),
        )
    }

    @Test
    fun parsesIpv6LiteralsBracketedAndBare() {
        val bracketed = DesktopEndpoint.parse("[2001:db8::1]:4000", 39103)
        assertEquals("2001:db8::1", bracketed.host)
        assertEquals(4000, bracketed.port)
        assertEquals("[2001:db8::1]:4000", bracketed.address)
        assertEquals(
            "ws://[2001:db8::1]:39103/video",
            DesktopEndpoint.webSocketUrl("[2001:db8::1]", 39103, "/video"),
        )

        val bare = DesktopEndpoint.parse("2001:db8::2", 39103)
        assertEquals("2001:db8::2", bare.host)
        assertEquals(39103, bare.port)
        assertEquals("2001:db8::2" to 39103, DesktopEndpoint.hostPort("2001:db8::2", 39103))
    }

    @Test
    fun rejectsMalformedAddresses() {
        val bad = listOf(
            "",
            "host with space",
            "ftp://desk",
            "desk:0",
            "desk:70000",
            "desk:",
            "user@desk",
        )
        for (value in bad) {
            var threw = false
            try {
                DesktopEndpoint.parse(value, 39103)
            } catch (_: IllegalArgumentException) {
                threw = true
            }
            assertTrue("expected parse to reject $value", threw)
        }
    }

    @Test
    fun loopbackDetectionHandlesIpv4Ipv6AndLocalhost() {
        assertTrue(DesktopEndpoint.isLoopback("127.0.0.1"))
        assertTrue(DesktopEndpoint.isLoopback("127.0.0.1:8765"))
        assertTrue(DesktopEndpoint.isLoopback("localhost"))
        assertTrue(DesktopEndpoint.isLoopback("ws://[::1]:39103/camera"))
        assertTrue(DesktopEndpoint.isLoopback("::1"))
        assertTrue(DesktopEndpoint.isLoopback("ws://::1"))
        assertTrue(DesktopEndpoint.isLoopback("[::1]:70000"))
        assertTrue(!DesktopEndpoint.isLoopback("192.168.1.5"))
        assertTrue(!DesktopEndpoint.isLoopback("desk.local:8765"))
        assertTrue(!DesktopEndpoint.isLoopback("127.example.com"))
    }

    @Test
    fun jsonLineReaderPreservesPipelinedBytesAndHandlesFragments() {
        val output = ByteArrayOutputStream()
        DesktopDiscovery.writeJsonLine(output, JSONObject().put("type", "first"))
        DesktopDiscovery.writeJsonLine(output, JSONObject().put("type", "second"))
        val reader = DesktopDiscovery.JsonLineReader(ByteArrayInputStream(output.toByteArray()))
        assertEquals("first", reader.readLine()?.optString("type"))
        assertEquals("second", reader.readLine()?.optString("type"))
        assertNull(reader.readLine())

        // A stream that dribbles one byte per read must still reassemble a line.
        val dribble = object : java.io.InputStream() {
            private val data = "{\"type\":\"frag\"}\r\n".toByteArray()
            private var index = 0
            override fun read(): Int = if (index < data.size) data[index++].toInt() else -1
        }
        val fragmented = DesktopDiscovery.JsonLineReader(dribble, chunkSize = 1)
        assertEquals("frag", fragmented.readLine()?.optString("type"))

        val overlong = DesktopDiscovery.JsonLineReader(
            ByteArrayInputStream(("x".repeat(64) + "\n").toByteArray()),
        )
        assertNull(overlong.readLine(maxBytes = 16))
    }
}
