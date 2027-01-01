package com.github.yeicor.openvrcardboard

import java.net.InetSocketAddress
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class RtpTransportTest {
    @Test
    fun rtpHeaderAndAuthUseSharedWireLayout() {
        val auth = byteArrayOf(1, 2, 3)
        val packet = RtpTransport.packRtp(
            payloadType = RtpTransport.PAYLOAD_CAMERA,
            sequence = 0x1234,
            timestamp = 0x12345678,
            ssrc = 0x01020304,
            payload = "hello".toByteArray(),
            marker = true,
            auth = auth,
        )
        assertEquals(0x80, packet[0].toInt() and 0xFF)
        assertEquals(0x80 or RtpTransport.PAYLOAD_CAMERA, packet[1].toInt() and 0xFF)
        assertArrayEquals(byteArrayOf(0x12, 0x34), packet.copyOfRange(2, 4))
        assertArrayEquals(byteArrayOf(0x12, 0x34, 0x56, 0x78), packet.copyOfRange(4, 8))
        assertArrayEquals(byteArrayOf(1, 2, 3, 4), packet.copyOfRange(8, 12))
        assertArrayEquals("hello".toByteArray(), packet.copyOfRange(12, 17))
        assertArrayEquals(auth, packet.copyOfRange(17, 20))

        val parsed = RtpTransport.unpackRtp(packet, authLength = auth.size)
        assertEquals(RtpTransport.PAYLOAD_CAMERA, parsed.payloadType)
        assertEquals(0x1234, parsed.sequence)
        assertEquals(0x12345678, parsed.timestamp)
        assertEquals(0x01020304, parsed.ssrc)
        assertTrue(parsed.marker)
        assertArrayEquals("hello".toByteArray(), parsed.payload)
        assertArrayEquals(auth, parsed.auth)
    }

    @Test
    fun fragmentsRespectMtuAndReassembleOutOfOrder() {
        val sent = ArrayList<ByteArray>()
        val sender = RtpFragmentSender(
            sink = { sent.add(it) },
            payloadType = RtpTransport.PAYLOAD_CAMERA,
            token = "secret",
            fec = false,
        )
        val frame = ByteArray(20_000) { ((it * 37) and 0xFF).toByte() }
        val count = sender.sendFrame(frame, frameId = 7)
        assertTrue(count > 10)
        assertTrue(sent.all { it.size <= RtpTransport.MTU })

        val receiver = RtpFragmentReceiver(
            payloadType = RtpTransport.PAYLOAD_CAMERA,
            token = "secret",
        )
        val completed = ArrayList<ByteArray>()
        var now = 0.0
        for (packet in sent.reversed()) {
            now += 0.001
            completed.addAll(receiver.addDatagram(packet, now = now))
        }
        assertEquals(1, completed.size)
        assertArrayEquals(frame, completed.single())
        assertEquals(1, receiver.framesCompleted)
        assertEquals(count, receiver.fragmentsReceived)
        assertTrue(receiver.reorderedFragments > 0)
        assertEquals(0, receiver.authFailures)
    }

    @Test
    fun receiverRejectsWrongTokenAndTampering() {
        val sent = ArrayList<ByteArray>()
        val sender = RtpFragmentSender(
            sink = { sent.add(it) },
            payloadType = RtpTransport.PAYLOAD_CAMERA,
            token = "secret",
            fec = false,
        )
        sender.sendFrame(ByteArray(1200) { 7 }, frameId = 1)

        val wrong = RtpFragmentReceiver(
            payloadType = RtpTransport.PAYLOAD_CAMERA,
            token = "other",
        )
        assertTrue(sent.all { wrong.addDatagram(it).isEmpty() })
        assertEquals(sent.size, wrong.authFailures)

        val good = RtpFragmentReceiver(
            payloadType = RtpTransport.PAYLOAD_CAMERA,
            token = "secret",
        )
        val tampered = sent[0].copyOf()
        tampered[tampered.lastIndex] = (tampered.last().toInt() xor 1).toByte()
        assertTrue(good.addDatagram(tampered).isEmpty())
        assertEquals(1, good.authFailures)
    }

    @Test
    fun xorParityRecoversOneLostFragment() {
        val sent = ArrayList<ByteArray>()
        val sender = RtpFragmentSender(
            sink = { sent.add(it) },
            payloadType = RtpTransport.PAYLOAD_CAMERA,
            token = "",
            fec = true,
        )
        val frame = ByteArray(9000) { ((it * 13) and 0xFF).toByte() }
        val packets = sender.sendFrame(frame, frameId = 11)
        val receiver = RtpFragmentReceiver(
            payloadType = RtpTransport.PAYLOAD_CAMERA,
            token = "",
        )
        val completed = ArrayList<ByteArray>()
        for (packet in sent.drop(1)) {
            completed.addAll(receiver.addDatagram(packet, now = 0.01))
        }
        assertEquals(1, completed.size)
        assertArrayEquals(frame, completed.single())
        assertEquals(1, receiver.fecRecovered)
        assertEquals(packets, sent.size)
    }

    @Test
    fun nackRetransmitRecoversMissingFragment() {
        val sent = ArrayList<ByteArray>()
        val sender = RtpFragmentSender(
            sink = { sent.add(it) },
            payloadType = RtpTransport.PAYLOAD_CAMERA,
            token = "secret",
            fec = false,
        )
        val frame = ByteArray(7000) { ((it * 7) and 0xFF).toByte() }
        sender.sendFrame(frame, frameId = 42)
        val original = sent.toList()
        val controls = ArrayList<ByteArray>()
        val receiver = RtpFragmentReceiver(
            payloadType = RtpTransport.PAYLOAD_CAMERA,
            token = "secret",
            controlSender = { packet, _ -> controls.add(packet) },
            frameTimeoutS = 0.5,
            nackDelayS = 0.02,
            nackIntervalS = 0.02,
        )
        val dropped = 2
        original.forEachIndexed { index, packet ->
            if (index != dropped) {
                assertTrue(receiver.addDatagram(packet, now = 0.0).isEmpty())
            }
        }
        assertTrue(controls.isEmpty())
        assertTrue(receiver.poll(now = 0.05).isEmpty())
        assertTrue(controls.isNotEmpty())
        assertTrue(receiver.nacksSent >= 1)

        val parsed = RtpTransport.unpackRtp(controls[0], authLength = 16)
        assertEquals(RtpTransport.PAYLOAD_CONTROL, parsed.payloadType)
        val control = RtpTransport.parseControl(parsed.payload)
        assertEquals(RtpTransport.CONTROL_NACK, control.controlType)
        assertEquals(42, control.frameId)
        assertEquals(listOf(dropped), control.missing)

        val handled = sender.handleControl(controls[0])
        assertNotNull(handled)
        assertEquals(RtpTransport.CONTROL_NACK, handled!!.controlType)
        assertEquals(1, sender.retransmits)
        assertEquals(original.size + 1, sent.size)
        val completed = receiver.addDatagram(sent.last(), now = 0.1)
        assertEquals(1, completed.size)
        assertArrayEquals(frame, completed.single())
    }

    @Test
    fun receiverReportAdaptsSenderAndKeyframeRequestIsDelivered() {
        val reports = ArrayList<RtpReport>()
        val keyframes = ArrayList<Int>()
        val sender = RtpFragmentSender(
            sink = {},
            payloadType = RtpTransport.PAYLOAD_CAMERA,
            token = "secret",
            fec = true,
            onReport = { reports.add(it) },
            onKeyframeRequest = { keyframes.add(it) },
        )
        val auth = Protocol.authTag("secret")
        val keyframe = RtpTransport.packRtp(
            RtpTransport.PAYLOAD_CONTROL,
            sequence = 99,
            timestamp = 0,
            ssrc = 0x01020304,
            payload = RtpTransport.packKeyframeRequest(7),
            auth = auth,
        )
        assertNotNull(sender.handleControl(keyframe))
        assertEquals(listOf(7), keyframes)

        val lossy = RtpReport(
            lossRatio = 0.08f,
            reorderRatio = 0.03f,
            jitterMs = 35f,
            reorderDepth = 4,
            fecPercent = 25,
            targetBitrateKbps = 12000,
        )
        val reportPacket = RtpTransport.packRtp(
            RtpTransport.PAYLOAD_CONTROL,
            sequence = 100,
            timestamp = 0,
            ssrc = 0x01020304,
            payload = RtpTransport.packReportControl(lossy),
            auth = auth,
        )
        assertNotNull(sender.handleControl(reportPacket))
        assertEquals(1, reports.size)
        assertEquals(0.08f, reports.last().lossRatio, 0.0001f)
        assertTrue(sender.fec)
        assertEquals(12000, sender.lastReport?.targetBitrateKbps)

        val clean = lossy.copy(fecPercent = 0, lossRatio = 0f, targetBitrateKbps = 50000)
        sender.handleControl(
            RtpTransport.packRtp(
                RtpTransport.PAYLOAD_CONTROL,
                sequence = 101,
                timestamp = 0,
                ssrc = 0x01020304,
                payload = RtpTransport.packReportControl(clean),
                auth = auth,
            ),
        )
        assertFalse(sender.fec)

        val controller = AdaptiveRtpController(initialBitrateKbps = 40000)
        val adapted = controller.update(0.1f, 0.05f, 40f)
        assertTrue(adapted.targetBitrateKbps < 40000)
        assertEquals(4, adapted.reorderDepth)
        assertEquals(25, adapted.fecPercent)
    }

    @Test
    fun rtpImuHeaderPayloadAndAuthRoundTrip() {
        val quaternion = floatArrayOf(0.1f, 0.2f, 0.3f, 0.9f)
        val gyro = floatArrayOf(1f, 2f, 3f)
        val accel = floatArrayOf(-1f, -2f, -3f)
        val auth = Protocol.authTag("secret")
        val packet = RtpTransport.packRtpImu(
            sequence = 0x12345,
            timestamp = 12.5,
            quaternion = quaternion,
            gyroscope = gyro,
            acceleration = accel,
            accuracy = 2,
            screenRotation = 1,
            authTag = auth,
        )
        assertTrue(RtpTransport.isRtpImu(packet))
        val header = RtpTransport.unpackRtp(packet, authLength = 0)
        assertEquals(RtpTransport.PAYLOAD_IMU, header.payloadType)
        assertEquals(0x2345, header.sequence)
        assertEquals(12 + RtpTransport.IMU_PAYLOAD_SIZE + Protocol.AUTH_SIZE, packet.size)

        val (sequence, payload, tag) = RtpTransport.parseRtpImu(packet)
        assertEquals(0x2345, sequence)
        assertEquals(RtpTransport.IMU_PAYLOAD_SIZE, payload.size)
        assertArrayEquals(auth, tag)
    }

    @Test
    fun udpReceiverDeliversFrameAndSendsFeedback() {
        val latch = CountDownLatch(1)
        val received = AtomicReference<ByteArray>()
        val receiver = RtpUdpReceiver(
            payloadType = RtpTransport.PAYLOAD_VIDEO,
            token = "secret",
            onFrame = {
                received.set(it)
                latch.countDown()
            },
            reportIntervalS = 0.05,
        )
        try {
            assertTrue(receiver.start())
            val connected = RtpUdpSender(
                destination = InetSocketAddress("127.0.0.1", receiver.localPort),
                payloadType = RtpTransport.PAYLOAD_VIDEO,
                token = "secret",
            )
            try {
                assertTrue(connected.start())
                val frame = ByteArray(5000) { ((it * 3) and 0xFF).toByte() }
                connected.sendFrame(frame, frameId = 0)
                assertTrue(latch.await(3, TimeUnit.SECONDS))
                assertArrayEquals(frame, received.get())
                val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(3)
                while (System.nanoTime() < deadline &&
                    connected.sender.reportsReceived == 0
                ) {
                    Thread.sleep(20)
                }
                assertTrue(connected.sender.reportsReceived > 0)
            } finally {
                connected.close()
            }
        } finally {
            receiver.stop()
        }
    }
}
