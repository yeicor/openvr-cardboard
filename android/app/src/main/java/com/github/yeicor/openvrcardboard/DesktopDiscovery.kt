package com.github.yeicor.openvrcardboard

import android.content.Context
import android.net.nsd.NsdManager
import android.net.nsd.NsdServiceInfo
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.util.Log
import org.json.JSONObject
import java.io.InputStream
import java.net.DatagramPacket
import java.net.DatagramSocket
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.NetworkInterface
import java.net.Socket
import java.util.concurrent.ConcurrentLinkedQueue
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

/** A desktop found through LAN broadcast or the USB ADB loopback tunnel. */
data class DesktopInfo(
    val desktopId: String,
    val desktopName: String,
    val host: String,
    val controlPort: Int,
    val imuPort: Int,
    val videoPort: Int,
    val cameraPort: Int,
    val transport: String,
    val paired: Boolean,
)

/**
 * Finds desktops without manual host entry.
 *
 * LAN: a JSON probe is broadcast over UDP to every interface broadcast
 * address, and Android's NSD/mDNS resolver looks for the desktop's
 * `_openvrcardboard._tcp.` service. mDNS is the primary path on networks that
 * filter UDP broadcast; every resolved service is verified with a direct TCP
 * probe, with the TXT record kept as a fallback when the probe is slow.
 * USB: the desktop ADB bridge runs `adb reverse` for the control and service
 * ports (wired ADB only), so a TCP probe to 127.0.0.1:39103 on the phone
 * reaches the desktop. Wireless ADB desktops are reached over the LAN instead
 * and are never reported as USB.
 */
object DesktopDiscovery {
    private const val TAG = "OpenVRCardboard"
    const val USB_HOST = "127.0.0.1"
    const val TRANSPORT_USB = "usb"
    const val TRANSPORT_LAN = "lan"
    const val NSD_SERVICE_TYPE = "_openvrcardboard._tcp."

    fun discover(
        phoneId: String,
        port: Int = PairingProtocol.DEFAULT_CONTROL_PORT,
        timeoutMs: Long = 1200,
        loopbackTimeoutMs: Int = 350,
        preferredDesktopId: String = "",
        context: Context? = null,
    ): List<DesktopInfo> {
        val safePort = port.coerceIn(1, 65535)
        val preferred = preferredDesktopId.trim()
        val found = linkedMapOf<String, DesktopInfo>()

        // Probe USB/loopback in parallel with LAN discovery: both paths use
        // independent sockets, and waiting serially for a slow loopback probe
        // used to delay Wi-Fi discovery on every connection attempt.
        val loopbackResult = AtomicReference<DesktopInfo?>(null)
        val loopbackDone = CountDownLatch(1)
        Thread({
            try {
                loopbackResult.set(probeLoopback(phoneId, safePort, loopbackTimeoutMs))
            } finally {
                loopbackDone.countDown()
            }
        }, "openvrcardboard-loopback-probe").apply {
            isDaemon = true
            start()
        }

        val nsd = context?.let { NsdDiscovery(it, phoneId) }
        nsd?.start()
        // NSD resolution needs a little longer than broadcast; still bounded.
        val effectiveTimeout = if (nsd != null) maxOf(timeoutMs, 2200L) else timeoutMs
        val deadline = System.nanoTime() + effectiveTimeout.coerceAtLeast(150) * 1_000_000L
        var quietDeadline = 0L
        val probe = JSONObject()
            .put("type", "ovrc_discover")
            .put("protocol", PairingProtocol.VERSION)
            .put("phone_id", phoneId)
            .toString()
            .plus("\n")
            .toByteArray(Charsets.UTF_8)
        val addresses = broadcastAddresses()
        var socket: DatagramSocket? = null
        try {
            socket = DatagramSocket(null).apply {
                reuseAddress = true
                broadcast = true
                bind(InetSocketAddress(0))
                soTimeout = 80
            }
            var lastProbe = 0L
            val buffer = ByteArray(4096)
            while (System.nanoTime() < deadline || found.isEmpty()) {
                val now = System.nanoTime()
                if (quietDeadline > 0L && now >= quietDeadline) break
                val usb = loopbackResult.get()
                if (usb != null && (preferred.isEmpty() || usb.desktopId == preferred)) {
                    break
                }
                if (nsd?.hasCandidates() == true && quietDeadline == 0L) {
                    // Give a second desktop a brief chance before stopping.
                    quietDeadline = now + 180_000_000L
                }
                if (now - lastProbe >= 260_000_000L) {
                    lastProbe = now
                    for (address in addresses) {
                        try {
                            socket.send(
                                DatagramPacket(
                                    probe,
                                    probe.size,
                                    address,
                                    safePort,
                                ),
                            )
                        } catch (_: Exception) {
                        }
                    }
                }
                if (System.nanoTime() >= deadline) break
                try {
                    val packet = DatagramPacket(buffer, buffer.size)
                    socket.receive(packet)
                    val payload = JSONObject(String(packet.data, 0, packet.length, Charsets.UTF_8))
                    val host = packet.address?.hostAddress ?: continue
                    val info = parseDesktopInfo(
                        payload,
                        host,
                        TRANSPORT_LAN,
                        null,
                    ) ?: continue
                    val existing = found[info.desktopId]
                    if (existing == null || existing.transport != TRANSPORT_USB) {
                        found[info.desktopId] = info
                    }
                    if (preferred.isNotEmpty() && found.containsKey(preferred)) {
                        break
                    }
                    if (quietDeadline == 0L) {
                        // Give other desktops a short window to answer, then
                        // stop instead of waiting out the full timeout.
                        quietDeadline = System.nanoTime() + 200_000_000L
                    }
                } catch (_: java.net.SocketTimeoutException) {
                } catch (_: Exception) {
                }
            }
        } catch (error: Exception) {
            Log.w(TAG, "discovery broadcast failed: ${error.message ?: error}")
        } finally {
            try {
                socket?.close()
            } catch (_: Exception) {
            }
        }
        // NSD callbacks run on the main looper; stop collecting once the
        // discovery window closes, then resolve the services we found.
        nsd?.stop()
        val nsdCandidates = nsd?.takeCandidates().orEmpty()
        // Usually finished by now (connection refused is immediate). Bound the
        // wait so a stuck loopback listener can never block LAN results.
        try {
            loopbackDone.await(
                loopbackTimeoutMs.coerceAtLeast(50).toLong() + 50L,
                TimeUnit.MILLISECONDS,
            )
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
        }
        loopbackResult.get()?.let { usb ->
            val existing = found[usb.desktopId]
            if (existing == null || existing.transport != TRANSPORT_USB) {
                found[usb.desktopId] = usb
            }
        }
        for (candidate in nsdCandidates) {
            val fromTxt = desktopInfoFromNsd(
                candidate.host,
                candidate.port,
                candidate.serviceName,
                candidate.attributes,
                TRANSPORT_LAN,
            )
            // Prefer a direct TCP identity probe: it confirms reachability and
            // includes the authoritative paired flag. Fall back to the mDNS
            // TXT record if the desktop is slow to answer the probe.
            val probed = probeHost(
                phoneId,
                candidate.host,
                candidate.port,
                timeoutMs = 650,
                transport = TRANSPORT_LAN,
            )
            val info = probed ?: fromTxt ?: continue
            val existing = found[info.desktopId]
            if (existing == null || existing.transport != TRANSPORT_USB) {
                found[info.desktopId] = info
            }
            if (preferred.isNotEmpty() && found.containsKey(preferred)) break
        }
        return found.values.toList()
    }

    /** User-facing route label. Only a real USB reverse tunnel is "USB". */
    fun transportLabel(transport: String): String = when (transport) {
        TRANSPORT_USB -> "USB"
        TRANSPORT_LAN -> "Wi‑Fi/LAN"
        else -> ""
    }

    /**
     * Normalise a reported transport against the actual address. A desktop on
     * a LAN address is always a network link even if a stale preference or
     * discovery reply claimed USB; only the loopback ADB tunnel is USB.
     */
    fun effectiveTransport(host: String, reported: String = ""): String =
        if (DesktopEndpoint.isLoopback(host)) {
            TRANSPORT_USB
        } else {
            TRANSPORT_LAN
        }

    /**
     * Pure TXT attribute decoding used by both NSD and unit tests. DNS-SD
     * keys are case-insensitive; values are UTF-8 text without NUL padding.
     */
    fun nsdTxt(attributes: Map<String, ByteArray>): Map<String, String> {
        val result = LinkedHashMap<String, String>()
        for ((rawKey, rawValue) in attributes) {
            val key = rawKey.trim().lowercase()
            if (key.isEmpty()) continue
            result[key] = String(rawValue, Charsets.UTF_8)
                .trim { it <= ' ' || it == '\u0000' }
        }
        return result
    }

    /**
     * Build a desktop identity from one resolved mDNS service. Missing TXT
     * fields fall back to the SRV port and conventional defaults; a record
     * without a desktop id or with an incompatible protocol is rejected so
     * the caller can fall back to a TCP probe.
     */
    fun desktopInfoFromNsd(
        host: String,
        port: Int,
        serviceName: String,
        attributes: Map<String, ByteArray>,
        transport: String = TRANSPORT_LAN,
    ): DesktopInfo? {
        val targetHost = host.trim()
        if (targetHost.isEmpty()) return null
        val txt = nsdTxt(attributes)
        val desktopId = txt["desktop_id"].orEmpty().trim()
        if (desktopId.isEmpty()) return null
        val rawProtocol = txt["protocol"]
        val protocol = if (rawProtocol.isNullOrBlank()) {
            PairingProtocol.VERSION
        } else {
            rawProtocol.trim().toIntOrNull() ?: return null
        }
        if (protocol != PairingProtocol.VERSION) return null
        val serviceLabel = serviceName
            .replace(Regex("\\s*\\([0-9A-Za-z]{1,12}\\)$"), "")
            .trim()
            .ifEmpty { "Desktop" }
        val name = txt["desktop_name"].orEmpty().trim().ifEmpty { serviceLabel }
        val controlPort = txt["control_port"]?.toIntOrNull()
            ?.takeIf { it in 1..65535 }
            ?: port.takeIf { it in 1..65535 }
            ?: PairingProtocol.DEFAULT_CONTROL_PORT
        val imuPort = txt["imu_port"]?.toIntOrNull()?.takeIf { it in 1..65535 } ?: 39101
        val videoPort = txt["video_port"]?.toIntOrNull()?.takeIf { it in 1..65535 } ?: 8765
        val cameraPort = txt["camera_port"]?.toIntOrNull()?.takeIf { it in 1..65535 } ?: 8766
        return DesktopInfo(
            desktopId = desktopId,
            desktopName = name,
            host = targetHost,
            controlPort = controlPort,
            imuPort = imuPort,
            videoPort = videoPort,
            cameraPort = cameraPort,
            transport = effectiveTransport(targetHost, transport),
            paired = false,
        )
    }

    private data class NsdCandidate(
        val host: String,
        val port: Int,
        val serviceName: String,
        val attributes: Map<String, ByteArray>,
    )

    /**
     * Thin NsdManager wrapper for `_openvrcardboard._tcp.`. All NsdManager
     * calls and callbacks stay on the main looper, while callers poll the
     * thread-safe candidate queue from the discovery worker thread. Failures
     * are best-effort: UDP broadcast and loopback probing continue unaffected.
     */
    private class NsdDiscovery(
        context: Context,
        @Suppress("unused") private val phoneId: String,
    ) {
        private val manager: NsdManager? =
            context.applicationContext.getSystemService(Context.NSD_SERVICE) as? NsdManager
        private val mainHandler = Handler(Looper.getMainLooper())
        private val candidates = ConcurrentLinkedQueue<NsdCandidate>()
        private val resolveQueue = ArrayDeque<NsdServiceInfo>()
        private val seenNames = HashSet<String>()
        @Volatile
        private var stopped = false
        private var resolving = false
        private var discoveryListener: NsdManager.DiscoveryListener? = null
        private var resolveListener: NsdManager.ResolveListener? = null

        fun start() {
            val nsdManager = manager ?: return
            mainHandler.post {
                if (stopped) return@post
                val listener = object : NsdManager.DiscoveryListener {
                    override fun onDiscoveryStarted(regType: String) = Unit

                    override fun onServiceFound(serviceInfo: NsdServiceInfo) {
                        if (stopped) return
                        val name = serviceInfo.serviceName.orEmpty()
                        if (name.isNotEmpty() && !seenNames.add(name)) return
                        resolveQueue.addLast(serviceInfo)
                        resolveNext()
                    }

                    override fun onServiceLost(serviceInfo: NsdServiceInfo) {
                        seenNames.remove(serviceInfo.serviceName.orEmpty())
                    }

                    override fun onDiscoveryStopped(serviceType: String) = Unit

                    override fun onStartDiscoveryFailed(serviceType: String, errorCode: Int) {
                        Log.w(TAG, "NSD discovery started failed ($errorCode)")
                    }

                    override fun onStopDiscoveryFailed(serviceType: String, errorCode: Int) {
                        Log.w(TAG, "NSD discovery stop failed ($errorCode)")
                    }
                }
                discoveryListener = listener
                try {
                    nsdManager.discoverServices(
                        NSD_SERVICE_TYPE,
                        NsdManager.PROTOCOL_DNS_SD,
                        listener,
                    )
                } catch (error: Exception) {
                    discoveryListener = null
                    Log.w(TAG, "NSD discovery failed: ${error.message ?: error}")
                }
            }
        }

        private fun resolveNext() {
            val service = manager ?: return
            if (stopped || resolving) return
            val next = resolveQueue.removeFirstOrNull() ?: return
            resolving = true
            val listener = object : NsdManager.ResolveListener {
                override fun onResolveFailed(serviceInfo: NsdServiceInfo, errorCode: Int) {
                    resolving = false
                    Log.d(TAG, "NSD resolve failed ($errorCode) for ${serviceInfo.serviceName}")
                    resolveNext()
                }

                override fun onServiceResolved(serviceInfo: NsdServiceInfo) {
                    resolving = false
                    val host = if (Build.VERSION.SDK_INT >=
                        Build.VERSION_CODES.UPSIDE_DOWN_CAKE
                    ) {
                        serviceInfo.hostAddresses.firstOrNull()?.hostAddress
                    } else {
                        @Suppress("DEPRECATION")
                        serviceInfo.host?.hostAddress
                    }
                    val port = serviceInfo.port
                    val attributes = try {
                        serviceInfo.attributes
                            ?.mapValues { entry -> entry.value.copyOf() }
                            ?: emptyMap()
                    } catch (_: Exception) {
                        emptyMap()
                    }
                    if (!stopped &&
                        !host.isNullOrBlank() &&
                        port in 1..65535
                    ) {
                        candidates.add(
                            NsdCandidate(
                                host = host,
                                port = port,
                                serviceName = serviceInfo.serviceName.orEmpty(),
                                attributes = attributes,
                            ),
                        )
                    }
                    resolveNext()
                }
            }
            resolveListener = listener
            try {
                @Suppress("DEPRECATION")
                service.resolveService(next, listener)
            } catch (error: Exception) {
                resolving = false
                Log.w(TAG, "NSD resolve failed: ${error.message ?: error}")
                resolveNext()
            }
        }

        fun hasCandidates(): Boolean = candidates.isNotEmpty()

        fun takeCandidates(): List<NsdCandidate> {
            val result = ArrayList<NsdCandidate>()
            while (true) {
                result.add(candidates.poll() ?: break)
            }
            return result
        }

        fun stop() {
            if (stopped) return
            stopped = true
            val listener = discoveryListener
            mainHandler.post {
                resolveQueue.clear()
                resolveListener = null
                discoveryListener = null
                if (listener != null && manager != null) {
                    try {
                        manager.stopServiceDiscovery(listener)
                    } catch (_: Exception) {
                    }
                }
            }
        }
    }

    fun probeLoopback(
        phoneId: String,
        port: Int = PairingProtocol.DEFAULT_CONTROL_PORT,
        timeoutMs: Int = 350,
    ): DesktopInfo? = probeHost(
        phoneId,
        USB_HOST,
        port,
        timeoutMs,
        TRANSPORT_USB,
    )

    fun probeHost(
        phoneId: String,
        host: String,
        port: Int = PairingProtocol.DEFAULT_CONTROL_PORT,
        timeoutMs: Int = 1200,
        transport: String = TRANSPORT_LAN,
    ): DesktopInfo? {
        val targetHost = host.trim()
        if (targetHost.isEmpty() || port !in 1..65535) return null
        return try {
            Socket().use { socket ->
                socket.tcpNoDelay = true
                socket.connect(
                    InetSocketAddress(targetHost, port),
                    timeoutMs.coerceAtLeast(100),
                )
                socket.soTimeout = timeoutMs.coerceAtLeast(500)
                writeJsonLine(
                    socket.getOutputStream(),
                    JSONObject()
                        .put("type", "discover")
                        .put("phone_id", phoneId),
                )
                val payload = JsonLineReader(socket.getInputStream()).readLine()
                    ?: return null
                parseDesktopInfo(
                    payload,
                    targetHost,
                    transport,
                    null,
                )
            }
        } catch (_: Exception) {
            null
        }
    }

    private fun broadcastAddresses(): List<InetAddress> {
        val result = LinkedHashSet<InetAddress>()
        try {
            result.add(InetAddress.getByName("255.255.255.255"))
        } catch (_: Exception) {
        }
        try {
            val interfaces = NetworkInterface.getNetworkInterfaces() ?: return result.toList()
            for (iface in interfaces.toList()) {
                if (!iface.isUp || iface.isLoopback) continue
                try {
                    for (address in iface.interfaceAddresses) {
                        address.broadcast?.let { result.add(it) }
                    }
                } catch (_: Exception) {
                }
            }
        } catch (_: Exception) {
        }
        return result.toList()
    }

    fun parseDesktopInfo(
        payload: JSONObject,
        host: String,
        transport: String,
        fallback: DesktopInfo?,
    ): DesktopInfo? {
        val type = payload.optString("type")
        if (type != "desktop_info" && type != "auth_ok" && type != "pair_ok" &&
            type != "pair_required" &&
            type != "pair_response"
        ) {
            return null
        }
        val desktopId = payload.optString("desktop_id").trim()
            .ifEmpty { fallback?.desktopId.orEmpty() }
        if (desktopId.isEmpty()) return null
        val protocol = payload.optInt("protocol", PairingProtocol.VERSION)
        if (protocol != PairingProtocol.VERSION) return null
        val name = payload.optString("desktop_name").trim()
            .ifEmpty { fallback?.desktopName ?: "Desktop" }
        val controlPort = positivePort(
            payload.optInt("control_port", 0),
            fallback?.controlPort ?: PairingProtocol.DEFAULT_CONTROL_PORT,
        )
        val imuPort = positivePort(payload.optInt("imu_port", 0), fallback?.imuPort ?: 39101)
        val videoPort = positivePort(payload.optInt("video_port", 0), fallback?.videoPort ?: 8765)
        val cameraPort = positivePort(payload.optInt("camera_port", 0), fallback?.cameraPort ?: 8766)
        val paired = payload.optBoolean("paired", fallback?.paired ?: false)
        return DesktopInfo(
            desktopId = desktopId,
            desktopName = name,
            host = host,
            controlPort = controlPort,
            imuPort = imuPort,
            videoPort = videoPort,
            cameraPort = cameraPort,
            transport = transport,
            paired = paired,
        )
    }

    private fun positivePort(value: Int, fallback: Int): Int =
        if (value in 1..65535) value else fallback

    /**
     * Buffered newline-delimited JSON reader for one socket.
     *
     * It reads 4 KiB chunks instead of one byte per syscall and keeps any
     * bytes received after a newline for the next call, so pipelined server
     * responses are never lost.
     */
    class JsonLineReader(
        private val input: InputStream,
        private val chunkSize: Int = 4096,
    ) {
        private var buffer = ByteArray(chunkSize)
        private var start = 0
        private var end = 0

        fun readLine(maxBytes: Int = 16 * 1024): JSONObject? {
            if (maxBytes <= 0) return null
            while (true) {
                for (index in start until end) {
                    if (buffer[index] == '\n'.code.toByte()) {
                        val length = index - start
                        if (length > maxBytes) return null
                        var lineLength = length
                        if (lineLength > 0 &&
                            buffer[start + lineLength - 1] == '\r'.code.toByte()
                        ) {
                            lineLength -= 1
                        }
                        val line = String(
                            buffer,
                            start,
                            lineLength,
                            Charsets.UTF_8,
                        )
                        start = index + 1
                        return try {
                            JSONObject(line)
                        } catch (_: Exception) {
                            null
                        }
                    }
                }
                val buffered = end - start
                if (buffered > maxBytes) return null
                if (start == end) {
                    start = 0
                    end = 0
                } else if (end == buffer.size) {
                    if (start > 0) {
                        System.arraycopy(buffer, start, buffer, 0, buffered)
                        start = 0
                        end = buffered
                    } else {
                        buffer = buffer.copyOf(maxOf(buffer.size * 2, maxBytes + 1))
                    }
                }
                val read = try {
                    input.read(
                        buffer,
                        end,
                        minOf(chunkSize, buffer.size - end),
                    )
                } catch (_: Exception) {
                    return null
                }
                if (read < 0) return null
                if (read == 0) continue
                end += read
            }
        }
    }

    fun readJsonLine(input: InputStream, maxBytes: Int = 16 * 1024): JSONObject? {
        // Single-line convenience helper. Connection code uses JsonLineReader
        // so pipelined bytes stay buffered between calls.
        if (maxBytes <= 0) return null
        val buffer = java.io.ByteArrayOutputStream()
        while (true) {
            val next = input.read()
            if (next < 0) return null
            if (next == '\n'.code) break
            if (buffer.size() >= maxBytes) return null
            buffer.write(next)
        }
        return try {
            JSONObject(String(buffer.toByteArray(), Charsets.UTF_8).trimEnd('\r'))
        } catch (_: Exception) {
            null
        }
    }

    fun writeJsonLine(output: java.io.OutputStream, payload: JSONObject) {
        output.write((payload.toString() + "\n").toByteArray(Charsets.UTF_8))
        output.flush()
    }
}
