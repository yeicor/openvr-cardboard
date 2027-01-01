package com.github.yeicor.openvrcardboard

import org.json.JSONObject
import java.net.InetSocketAddress
import java.net.Socket
import java.net.SocketTimeoutException

/** Authenticated control requests to a discovered desktop's TCP endpoint. */
object DesktopControl {
    const val PAIRING_EXPIRED_MESSAGE =
        "Pairing expired — tap Start to pair this phone again"

    // Slightly longer than the desktop's 180 s approval window so the phone
    // receives the desktop's final answer instead of timing out first.
    const val PAIR_APPROVAL_TIMEOUT_MS = 190_000

    sealed class AuthResult {
        data class Authenticated(val desktop: DesktopInfo, val token: String) : AuthResult()
        data class PairRequired(val desktop: DesktopInfo) : AuthResult()
        data class Failed(val message: String) : AuthResult()
    }

    sealed class PairResult {
        data class Success(val desktop: DesktopInfo, val token: String) : PairResult()
        data class Denied(val message: String) : PairResult()
        data class Failed(val message: String) : PairResult()
    }

    fun authenticate(
        desktop: DesktopInfo,
        phoneId: String,
        token: String,
        connectTimeoutMs: Int = 4000,
        readTimeoutMs: Int = 4000,
    ): AuthResult {
        if (token.isBlank()) return AuthResult.PairRequired(desktop)
        return try {
            Socket().use { socket ->
                socket.tcpNoDelay = true
                socket.connect(
                    InetSocketAddress(desktop.host, desktop.controlPort),
                    connectTimeoutMs,
                )
                socket.soTimeout = readTimeoutMs
                val nonce = PairingProtocol.randomHex(16)
                val proof = PairingProtocol.authProof(
                    token,
                    phoneId,
                    desktop.desktopId,
                    nonce,
                )
                DesktopDiscovery.writeJsonLine(
                    socket.getOutputStream(),
                    JSONObject()
                        .put("type", "auth")
                        .put("phone_id", phoneId)
                        .put("desktop_id", desktop.desktopId)
                        .put("nonce", nonce)
                        .put("proof", proof),
                )
                val reader = DesktopDiscovery.JsonLineReader(socket.getInputStream())
                val response = reader.readLine()
                    ?: return AuthResult.Failed("Desktop closed the pairing check")
                when (response.optString("type")) {
                    "auth_ok" -> {
                        val updated = DesktopDiscovery.parseDesktopInfo(
                            response,
                            desktop.host,
                            desktop.transport,
                            desktop,
                        ) ?: return AuthResult.Failed("Desktop returned an invalid identity")
                        AuthResult.Authenticated(updated, token)
                    }
                    "pair_required" -> {
                        val updated = DesktopDiscovery.parseDesktopInfo(
                            response,
                            desktop.host,
                            desktop.transport,
                            desktop,
                        ) ?: desktop
                        AuthResult.PairRequired(updated)
                    }
                    else -> AuthResult.Failed(
                        response.optString("message", "Desktop rejected the pairing token"),
                    )
                }
            }
        } catch (error: Exception) {
            AuthResult.Failed(error.message ?: "Could not reach the desktop")
        }
    }

    fun pair(
        desktop: DesktopInfo,
        phoneId: String,
        phoneName: String,
        code: String,
        nonce: String,
        connectTimeoutMs: Int = 5000,
        approvalTimeoutMs: Int = PAIR_APPROVAL_TIMEOUT_MS,
        onSocketReady: (((() -> Unit)) -> Unit)? = null,
    ): PairResult {
        return try {
            Socket().use { socket ->
                socket.tcpNoDelay = true
                socket.connect(
                    InetSocketAddress(desktop.host, desktop.controlPort),
                    connectTimeoutMs,
                )
                socket.soTimeout = approvalTimeoutMs
                onSocketReady?.invoke {
                    try {
                        socket.close()
                    } catch (_: Exception) {
                    }
                }
                DesktopDiscovery.writeJsonLine(
                    socket.getOutputStream(),
                    JSONObject()
                        .put("type", "pair_request")
                        .put("protocol", PairingProtocol.VERSION)
                        .put("phone_id", phoneId)
                        .put("phone_name", phoneName)
                        .put("desktop_id", desktop.desktopId)
                        .put("nonce", nonce)
                        .put("code", code),
                )
                val reader = DesktopDiscovery.JsonLineReader(socket.getInputStream())
                val response = reader.readLine()
                    ?: return PairResult.Failed("Desktop closed the connection")
                when (response.optString("type")) {
                    "pair_denied" -> PairResult.Denied(
                        response.optString("message", "Desktop declined pairing"),
                    )
                    "pair_busy" -> PairResult.Failed(
                        "Another phone is pairing with this desktop — wait a moment and try again",
                    )
                    "error" -> PairResult.Failed(
                        response.optString("message", "Desktop could not start pairing"),
                    )
                    "pair_response" -> {
                        val desktopId = response.optString("desktop_id").trim()
                        val desktopName = response.optString("desktop_name").trim()
                            .ifEmpty { desktop.desktopName }
                        if (desktopId.isEmpty() || desktopId != desktop.desktopId) {
                            return PairResult.Failed("Desktop identity changed during pairing")
                        }
                        val nonce2 = response.optString("nonce").trim()
                        val cipherHex = response.optString("token").trim()
                        val proof = response.optString("proof").trim()
                        val key = try {
                            PairingProtocol.pairingKey(code, nonce)
                        } catch (error: Exception) {
                            return PairResult.Failed(
                                error.message ?: "Invalid pairing parameters",
                            )
                        }
                        val token = PairingProtocol.unsealToken(
                            key = key,
                            cipherHex = cipherHex,
                            proof = proof,
                            nonce = nonce,
                            nonce2 = nonce2,
                            phoneId = phoneId,
                            desktopId = desktopId,
                        ) ?: return PairResult.Failed(
                            "Pairing confirmation failed; check the code on both screens",
                        )
                        val confirm = PairingProtocol.confirmProof(
                            key,
                            phoneId,
                            desktopId,
                            nonce,
                            nonce2,
                        )
                        DesktopDiscovery.writeJsonLine(
                            socket.getOutputStream(),
                            JSONObject()
                                .put("type", "pair_confirm")
                                .put("proof", confirm),
                        )
                        socket.soTimeout = 10_000
                        val finalResponse = reader.readLine()
                            ?: return PairResult.Failed("Desktop did not confirm pairing")
                        if (finalResponse.optString("type") != "pair_ok") {
                            return PairResult.Denied(
                                finalResponse.optString("message", "Desktop did not confirm pairing"),
                            )
                        }
                        val updated = DesktopDiscovery.parseDesktopInfo(
                            finalResponse,
                            desktop.host,
                            desktop.transport,
                            desktop,
                        )?.copy(desktopName = desktopName, paired = true)
                            ?: desktop.copy(desktopName = desktopName, paired = true)
                        PairResult.Success(updated, token)
                    }
                    else -> PairResult.Failed(
                        response.optString("message", "Desktop returned an unexpected response"),
                    )
                }
            }
        } catch (_: SocketTimeoutException) {
            PairResult.Failed("Timed out waiting for desktop approval")
        } catch (error: Exception) {
            PairResult.Failed(error.message ?: "Pairing connection failed")
        }
    }
}
