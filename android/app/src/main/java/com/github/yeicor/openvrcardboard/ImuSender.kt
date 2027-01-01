package com.github.yeicor.openvrcardboard

import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import java.io.InputStream
import java.io.OutputStream
import java.net.DatagramPacket
import java.net.DatagramSocket
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.Socket
import java.net.SocketTimeoutException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Incremental reader for the desktop's 4-byte big-endian length-prefixed TCP
 * frames. Partial header/payload progress is kept inside the reader so a
 * [SocketTimeoutException] mid-frame cannot discard already received bytes
 * and desynchronise the stream.
 */
internal class TcpFrameReader {
    private val header = ByteArray(4)
    private var headerRead = 0
    private var payload: ByteArray? = null
    private var payloadRead = 0

    /**
     * Return the next complete payload, or null on EOF / an invalid length.
     *
     * A [SocketTimeoutException] from [input] propagates after preserving all
     * progress made so far; callers retry [nextFrame] with the same stream.
     */
    fun nextFrame(input: InputStream): ByteArray? {
        while (true) {
            val body = payload
            if (body == null) {
                val count = input.read(header, headerRead, header.size - headerRead)
                if (count < 0) return null
                if (count == 0) continue
                headerRead += count
                if (headerRead == header.size) {
                    val length =
                        ((header[0].toInt() and 0xFF) shl 24) or
                            ((header[1].toInt() and 0xFF) shl 16) or
                            ((header[2].toInt() and 0xFF) shl 8) or
                            (header[3].toInt() and 0xFF)
                    if (length <= 0 || length > MAX_FRAME_BYTES) return null
                    payload = ByteArray(length)
                    payloadRead = 0
                    headerRead = 0
                }
            } else {
                val count = input.read(body, payloadRead, body.size - payloadRead)
                if (count < 0) return null
                if (count == 0) continue
                payloadRead += count
                if (payloadRead == body.size) {
                    payload = null
                    payloadRead = 0
                    return body
                }
            }
        }
    }

    companion object {
        const val MAX_FRAME_BYTES = 4096
    }
}

/**
 * Streams rotation vector, gyroscope and linear acceleration samples.
 *
 * Normal LAN connections use UDP. USB connections discovered through the
 * desktop's ADB reverse tunnel cannot forward UDP, so the same binary packets
 * are sent over a TCP socket with a 4-byte big-endian length prefix in both
 * directions (desktop TIME_PONG replies use the same framing).
 *
 * Packets are sent from the rotation-vector callback (at the requested sensor
 * period) so the latest orientation always wins. A second thread answers the
 * desktop clock-sync pings; the offset is diagnostic but exposed for status.
 */
class ImuSender(
    private val host: String,
    private val port: Int,
    sensorHz: Int,
    private val token: String,
    private val rotationProvider: () -> Int,
    private val listener: Listener,
    private val useTcp: Boolean = false,
) : SensorEventListener {

    interface Listener {
        fun onImuStatus(message: String)
        fun onImuError(message: String)

        /** Network telemetry warning, or an empty string when the link is clean. */
        fun onImuWarning(message: String) {}
    }

    private val sensorManager: SensorManager
    private val sensorThread: HandlerThread
    private val sensorHandler: Handler
    private val running = AtomicBoolean(false)
    private val lifecycleLock = Any()
    private var sendSequence = 0
    private var socket: DatagramSocket? = null
    private var tcpSocket: Socket? = null
    private var tcpOutput: OutputStream? = null
    private val tcpWriteLock = Any()
    private var target: InetSocketAddress? = null
    private var receiveThread: Thread? = null
    private var pingThread: Thread? = null

    @Volatile
    private var rtpImu = false

    private var rotationSensor: Sensor? = null
    private var gyroSensor: Sensor? = null
    private var accelSensor: Sensor? = null

    private val gyroscope = FloatArray(3)
    private val acceleration = FloatArray(3)
    private var accuracy = 0
    private var lastStatusAt = 0L
    private var lastSentTimestampNs = 0L
    private var gyroTimestampNs = 0L
    private var accelTimestampNs = 0L
    private val gyroSample = FloatArray(3)
    private val accelSample = FloatArray(3)
    private val rotationSample = FloatArray(4)
    private var pendingRotationTimestampNs = 0L
    private var endpointHost = host
    private var endpointPort = port

    @Volatile
    var packetsSent: Long = 0L
        private set

    @Volatile
    var lastError: String = ""
        private set

    @Volatile
    var clockOffsetMs: Double = 0.0
        private set

    /** Latest desktop network telemetry, if the desktop has sent any. */
    @Volatile
    var lastFeedback: NetFeedback? = null
        private set

    /**
     * Switch the IMU sample path to RTP/UDP after the desktop advertises
     * `imu_transport: "rtp_udp"`. Clock sync and feedback stay on the legacy
     * OVRC UDP path, and USB/TCP never uses RTP.
     */
    fun enableRtpImu() {
        if (useTcp) return
        rtpImu = true
    }

    /** Latest user-visible network warning; empty on a clean link. */
    @Volatile
    var networkWarning: String = ""
        private set

    /** Bounded reorder depth recommended by the desktop (1..8). */
    @Volatile
    var recommendedReorderDepth: Int = 1
        private set

    private var lastNotifiedWarning = ""

    private val authTag = Protocol.authTag(token)
    private val buffer = ByteBuffer.allocate(Protocol.IMU_SIZE + authTag.size)
        .order(ByteOrder.LITTLE_ENDIAN)
    private val tcpHeader = ByteBuffer.allocate(4).order(ByteOrder.BIG_ENDIAN)
    private val receiveBuffer = ByteArray(128)
    private val sendRotation = Runnable {
        if (!running.get()) return@Runnable
        val timestamp = pendingRotationTimestampNs
        pairSensors(timestamp)
        sendPacket(timestamp, rotationSample)
    }
    private val clockSync = ClockSyncEstimator()

    private val periodUs: Int = (1_000_000 / sensorHz.coerceIn(10, 400)).coerceAtLeast(1)

    init {
        val context = AppContextHolder.context
        sensorManager = context.getSystemService(SensorManager::class.java)
        rotationSensor = sensorManager.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)
        gyroSensor = sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
        accelSensor = sensorManager.getDefaultSensor(Sensor.TYPE_LINEAR_ACCELERATION)
        sensorThread = HandlerThread("openvrcardboard-imu").also { it.start() }
        sensorHandler = Handler(sensorThread.looper)
    }

    val clockSource: Int
        get() = if (clockOffsetMs == 0.0) 0 else 1

    fun start() {
        if (running.getAndSet(true)) return
        val rotation = rotationSensor
        if (rotation == null) {
            running.set(false)
            lastError = "No rotation-vector sensor on this phone"
            quitSensorThread()
            listener.onImuError(lastError)
            return
        }
        try {
            val (parsedHost, parsedPort) = DesktopEndpoint.hostPort(host, port)
            endpointHost = parsedHost
            endpointPort = parsedPort
        } catch (error: Exception) {
            running.set(false)
            lastError = error.message ?: "invalid desktop address"
            quitSensorThread()
            listener.onImuError("Invalid desktop address: $lastError")
            return
        }
        // TCP connect can block (and Android rejects socket I/O on the main
        // thread), so establish the transport on a worker thread.
        Thread({
            val ready = openTransport()
            if (!ready) return@Thread
            var started = false
            synchronized(lifecycleLock) {
                if (running.get()) {
                    try {
                        sensorManager.registerListener(this, rotation, periodUs, sensorHandler)
                        gyroSensor?.let {
                            sensorManager.registerListener(this, it, periodUs, sensorHandler)
                        }
                        accelSensor?.let {
                            sensorManager.registerListener(this, it, periodUs, sensorHandler)
                        }
                        started = startClockSync()
                    } catch (error: Exception) {
                        failTransport(
                            "IMU setup failed: " +
                                (error.message ?: error.javaClass.simpleName),
                        )
                    }
                }
            }
            if (started) {
                listener.onImuStatus(
                    "IMU ${sensorHz()} Hz ${if (useTcp) "USB TCP" else "UDP"} → " +
                        DesktopEndpoint.displayAddress(host, port),
                )
            }
        }, "openvrcardboard-imu-connect").apply { isDaemon = true }.start()
    }

    private fun openTransport(): Boolean {
        val tcpSock: Socket? = if (useTcp) Socket() else null
        val udpSock: DatagramSocket? = if (!useTcp) DatagramSocket() else null
        try {
            val address = InetAddress.getByName(endpointHost)
            if (tcpSock != null) {
                tcpSock.tcpNoDelay = true
                tcpSock.connect(InetSocketAddress(address, endpointPort), 3000)
                tcpSock.soTimeout = 500
                val output = tcpSock.getOutputStream()
                synchronized(lifecycleLock) {
                    if (!running.get()) return false
                    tcpSocket = tcpSock
                    tcpOutput = output
                }
            } else if (udpSock != null) {
                udpSock.soTimeout = 500
                val destination = InetSocketAddress(address, endpointPort)
                synchronized(lifecycleLock) {
                    if (!running.get()) return false
                    socket = udpSock
                    target = destination
                }
            }
            return true
        } catch (error: Exception) {
            closeTransport(tcpSock, udpSock)
            val wasRunning = running.getAndSet(false)
            if (wasRunning) {
                lastError = error.message ?: error.javaClass.simpleName
                quitSensorThread()
                listener.onImuError(
                    (if (useTcp) "USB TCP setup failed: " else "UDP setup failed: ") +
                        lastError,
                )
            }
            return false
        } finally {
            // Covers a stop() that raced with connect: release our local
            // sockets if the transport was never installed.
            if (!running.get()) closeTransport(tcpSock, udpSock)
        }
    }

    private fun closeTransport(tcpSock: Socket?, udpSock: DatagramSocket?) {
        try {
            tcpSock?.close()
        } catch (_: Exception) {
        }
        try {
            udpSock?.close()
        } catch (_: Exception) {
        }
    }

    private fun quitSensorThread() {
        try {
            sensorThread.quitSafely()
        } catch (_: Exception) {
        }
    }

    fun stop() {
        if (!running.getAndSet(false)) return
        synchronized(lifecycleLock) {
            sensorManager.unregisterListener(this)
            stopSockets()
        }
        clearFeedbackState()
        quitSensorThread()
        listener.onImuStatus("IMU stopped")
    }

    /** Tear down once after a socket/sensor failure and report it to the UI. */
    private fun failTransport(message: String) {
        if (!running.getAndSet(false)) return
        lastError = message
        try {
            sensorManager.unregisterListener(this)
        } catch (_: Exception) {
        }
        synchronized(lifecycleLock) {
            stopSockets()
        }
        clearFeedbackState()
        quitSensorThread()
        listener.onImuError(message)
    }

    private fun clearFeedbackState() {
        lastFeedback = null
        networkWarning = ""
        recommendedReorderDepth = 1
        if (lastNotifiedWarning.isNotEmpty()) {
            lastNotifiedWarning = ""
            listener.onImuWarning("")
        }
    }

    private fun sensorHz(): Int = 1_000_000 / periodUs

    private fun stopSockets() {
        try {
            socket?.close()
        } catch (_: Exception) {
        }
        socket = null
        try {
            tcpSocket?.close()
        } catch (_: Exception) {
        }
        tcpSocket = null
        synchronized(tcpWriteLock) {
            tcpOutput = null
        }
        receiveThread?.interrupt()
        receiveThread = null
        pingThread?.interrupt()
        pingThread = null
    }

    /** Send one complete packet over UDP or a length-prefixed TCP frame. */
    @Throws(Exception::class)
    private fun sendFrame(packet: ByteArray) {
        if (useTcp) {
            synchronized(tcpWriteLock) {
                val out = tcpOutput ?: throw java.io.IOException("IMU TCP socket is closed")
                tcpHeader.clear()
                tcpHeader.putInt(packet.size)
                out.write(tcpHeader.array())
                out.write(packet)
                out.flush()
            }
            return
        }
        val sock = socket ?: throw java.io.IOException("IMU UDP socket is closed")
        val destination = target ?: throw java.io.IOException("IMU destination is missing")
        sock.send(DatagramPacket(packet, packet.size, destination))
    }

    private fun startClockSync(): Boolean {
        pingThread = Thread({
            var pingSequence = 0
            while (running.get() && !Thread.currentThread().isInterrupted) {
                try {
                    val clientTime = SystemClock.elapsedRealtimeNanos() / 1e9
                    val ping = Protocol.timePingPacket(pingSequence++, clientTime, authTag)
                    sendFrame(ping)
                    Thread.sleep(5000)
                } catch (_: InterruptedException) {
                    break
                } catch (error: Exception) {
                    if (!running.get()) break
                    val detail = error.message ?: error.javaClass.simpleName
                    failTransport("IMU send failed: $detail")
                    break
                }
            }
        }, "openvrcardboard-time-ping").also { it.isDaemon = true }
        try {
            pingThread?.start()
        } catch (error: Exception) {
            failTransport(
                "IMU setup failed: " + (error.message ?: error.javaClass.simpleName),
            )
            return false
        }

        receiveThread = Thread({
            if (useTcp) {
                val sock = tcpSocket
                if (sock != null) {
                    try {
                        val input: InputStream = sock.getInputStream()
                        val reader = TcpFrameReader()
                        while (running.get() &&
                            !Thread.currentThread().isInterrupted
                        ) {
                            val frame = try {
                                reader.nextFrame(input)
                            } catch (_: SocketTimeoutException) {
                                continue
                            } catch (error: Exception) {
                                if (running.get()) {
                                    val detail =
                                        error.message ?: error.javaClass.simpleName
                                    failTransport("IMU receive failed: $detail")
                                }
                                break
                            }
                            if (frame == null) {
                                if (running.get()) {
                                    failTransport("IMU connection closed")
                                }
                                break
                            }
                            applyControlPacket(frame, frame.size)
                        }
                    } catch (error: Exception) {
                        if (running.get()) {
                            val detail = error.message ?: error.javaClass.simpleName
                            failTransport("IMU receive failed: $detail")
                        }
                    }
                }
            } else {
                val sock = socket
                if (sock != null) {
                    while (running.get() && !Thread.currentThread().isInterrupted) {
                        try {
                            val packet = DatagramPacket(receiveBuffer, receiveBuffer.size)
                            sock.receive(packet)
                            applyControlPacket(packet.data, packet.length)
                        } catch (_: InterruptedException) {
                            break
                        } catch (_: SocketTimeoutException) {
                        } catch (error: Exception) {
                            if (running.get()) {
                                val detail =
                                    error.message ?: error.javaClass.simpleName
                                failTransport("IMU receive failed: $detail")
                            }
                            break
                        }
                    }
                }
            }
        }, "openvrcardboard-time-recv").also { it.isDaemon = true }
        try {
            receiveThread?.start()
        } catch (error: Exception) {
            failTransport(
                "IMU setup failed: " + (error.message ?: error.javaClass.simpleName),
            )
            return false
        }
        return true
    }

    private fun applyControlPacket(data: ByteArray, length: Int) {
        when (Protocol.packetType(data, length)) {
            Protocol.TYPE_TIME_PONG -> applyTimePong(data, length)
            Protocol.TYPE_NET_FEEDBACK -> applyNetFeedback(data, length)
        }
    }

    private fun applyTimePong(data: ByteArray, length: Int) {
        val client = Protocol.clientTime(data, length) ?: return
        val server = Protocol.serverTime(data, length) ?: return
        val now = SystemClock.elapsedRealtimeNanos() / 1e9
        val offset = clockSync.record(client, server, now) ?: return
        clockOffsetMs = offset
    }

    private fun applyNetFeedback(data: ByteArray, length: Int) {
        val feedback = Protocol.netFeedback(data, length) ?: return
        lastFeedback = feedback
        recommendedReorderDepth = feedback.reorderDepth.coerceIn(1, Protocol.MAX_REORDER_DEPTH)
        val warning = StatusFormat.networkWarning(feedback)
        networkWarning = warning
        if (warning != lastNotifiedWarning) {
            lastNotifiedWarning = warning
            listener.onImuWarning(warning)
        }
    }

    private fun sendPacket(sensorTimestampNs: Long, orientation: FloatArray) {
        if (!running.get()) return
        if (sensorTimestampNs <= lastSentTimestampNs) return
        lastSentTimestampNs = sensorTimestampNs
        // Pair the three sensors by their own event timestamps.  The rotation
        // callback fires first in a sensor batch, so a small post below lets
        // the gyro and accelerometer events for the same instant land before
        // the packet is built.
        val timestamp = sensorTimestampNs / 1e9
        try {
            val packet = if (rtpImu) {
                RtpTransport.packRtpImu(
                    sequence = sendSequence++,
                    timestamp = timestamp,
                    quaternion = orientation,
                    gyroscope = gyroscope,
                    acceleration = acceleration,
                    accuracy = accuracy,
                    screenRotation = rotationProvider(),
                    authTag = authTag,
                )
            } else {
                Protocol.writeImu(
                    buffer,
                    sendSequence++,
                    timestamp,
                    orientation,
                    gyroscope,
                    acceleration,
                    accuracy,
                    rotationProvider(),
                    authTag,
                )
                buffer.array()
            }
            sendFrame(packet)
            packetsSent += 1
            lastError = ""
            val now = SystemClock.elapsedRealtime()
            if (now - lastStatusAt > 1000) {
                lastStatusAt = now
                listener.onImuStatus(
                    StatusFormat.imuStatus(
                        sensorHz(),
                        packetsSent,
                        clockOffsetMs,
                    ),
                )
            }
        } catch (error: Exception) {
            if (!running.get()) return
            val message = error.message ?: error.javaClass.simpleName
            failTransport("IMU send failed: $message")
        }
    }

    /** Copy fresh gyro and accelerometer values closest to [timestampNs]. */
    private fun pairSensors(timestampNs: Long) {
        if (gyroTimestampNs != 0L &&
            kotlin.math.abs(gyroTimestampNs - timestampNs) <= 50_000_000L
        ) {
            System.arraycopy(gyroSample, 0, gyroscope, 0, 3)
        } else {
            gyroscope.fill(0f)
        }
        if (accelTimestampNs != 0L &&
            kotlin.math.abs(accelTimestampNs - timestampNs) <= 50_000_000L
        ) {
            System.arraycopy(accelSample, 0, acceleration, 0, 3)
        } else {
            acceleration.fill(0f)
        }
    }

    override fun onSensorChanged(event: SensorEvent) {
        when (event.sensor.type) {
            Sensor.TYPE_ROTATION_VECTOR -> {
                // Android provides x, y, z, w in that order.
                val count = minOf(4, event.values.size)
                for (index in 0 until count) {
                    rotationSample[index] = event.values[index]
                }
                val timestamp = event.timestamp
                pendingRotationTimestampNs = timestamp
                sensorHandler.removeCallbacks(sendRotation)
                sensorHandler.postDelayed(sendRotation, 2L)
            }
            Sensor.TYPE_GYROSCOPE -> {
                System.arraycopy(event.values, 0, gyroSample, 0, minOf(3, event.values.size))
                gyroTimestampNs = event.timestamp
            }
            Sensor.TYPE_LINEAR_ACCELERATION -> {
                System.arraycopy(event.values, 0, accelSample, 0, minOf(3, event.values.size))
                accelTimestampNs = event.timestamp
            }
        }
    }

    override fun onAccuracyChanged(sensor: Sensor, newAccuracy: Int) {
        if (sensor.type == Sensor.TYPE_ROTATION_VECTOR) {
            accuracy = newAccuracy.coerceIn(0, 3)
        }
    }
}
