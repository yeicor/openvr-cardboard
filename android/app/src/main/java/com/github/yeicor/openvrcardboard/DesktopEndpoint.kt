package com.github.yeicor.openvrcardboard

import java.net.URI
import java.net.URISyntaxException
import java.net.URLEncoder

/** Normalized desktop address shared by discovery, control, video, camera and IMU. */
data class DesktopAddress(
    val host: String,
    val port: Int,
    val secure: Boolean,
    val path: String,
    val query: String?,
) {
    val address: String
        get() {
            val authority = if (host.contains(':')) "[$host]" else host
            return "$authority:$port"
        }

    val scheme: String
        get() = if (secure) "wss" else "ws"
}

/**
 * Parses the manually typed desktop address once for every transport.
 *
 * Accepted forms are `host`, `host:port`, bracketed or bare IPv6 literals and
 * full `ws://` / `wss://` URLs (with optional path, query and port). The parser
 * deliberately performs no DNS lookup so it is safe to call on the UI thread.
 */
object DesktopEndpoint {
    fun parse(
        raw: String,
        defaultPort: Int,
        defaultPath: String = "",
    ): DesktopAddress {
        val text = raw.trim()
        require(text.isNotEmpty()) { "Enter the desktop address" }
        require(text.none { it.isWhitespace() }) {
            "The desktop address must not contain spaces"
        }
        require(defaultPort in 1..65535) { "Invalid default port" }
        val hasScheme = text.contains("://")
        val schemeIndex = text.indexOf("://")
        var secure = false
        var candidate: String
        if (hasScheme) {
            val scheme = text.substring(0, schemeIndex).lowercase()
            require(scheme == "ws" || scheme == "wss") {
                "Only ws:// and wss:// URLs are supported"
            }
            secure = scheme == "wss"
            candidate = text
        } else {
            // A bare IPv6 literal contains at least two colons. Bracket it
            // before handing it to URI so its authority parses correctly.
            val authorityEnd = text.indexOfAny(charArrayOf('/', '?', '#')).let {
                if (it < 0) text.length else it
            }
            val authority = text.substring(0, authorityEnd)
            require(authority.isNotEmpty()) { "Missing desktop host" }
            val normalized = if (authority.startsWith("[")) {
                authority
            } else if (authority.count { it == ':' } >= 2) {
                "[$authority]"
            } else {
                authority
            }
            candidate = "ws://$normalized" + text.substring(authorityEnd)
        }
        val uri = try {
            URI(candidate)
        } catch (_: URISyntaxException) {
            throw IllegalArgumentException("The desktop address is not valid")
        }
        val authority = uri.rawAuthority
            ?: throw IllegalArgumentException("Missing desktop host")
        require(!authority.endsWith(":")) { "Missing desktop port" }
        if (uri.rawUserInfo != null) {
            throw IllegalArgumentException("User names are not supported in the address")
        }
        val host = uri.host?.takeIf { it.isNotBlank() }
            ?: throw IllegalArgumentException("The desktop host or port is not valid")
        val parsedPort = uri.port
        val port = when {
            parsedPort == -1 -> defaultPort
            parsedPort in 1..65535 -> parsedPort
            else -> throw IllegalArgumentException("Ports must be between 1 and 65535")
        }
        val rawPath = uri.rawPath.orEmpty()
        val path = if (rawPath.isEmpty() || rawPath == "/") {
            defaultPath
        } else {
            rawPath
        }
        require(path.isEmpty() || path.startsWith("/")) {
            "The desktop address path is not valid"
        }
        val cleanHost = host.removeSurrounding("[", "]")
        return DesktopAddress(cleanHost, port, secure, path, uri.rawQuery)
    }

    /** Build the WebSocket URL for a stream, preserving an explicit path/query. */
    fun webSocketUrl(
        raw: String,
        defaultPort: Int,
        defaultPath: String,
        token: String = "",
    ): String {
        val endpoint = parse(raw, defaultPort, defaultPath)
        val authority = if (endpoint.host.contains(':')) {
            "[${endpoint.host}]"
        } else {
            endpoint.host
        }
        val path = endpoint.path.ifEmpty { defaultPath }
        val query = endpoint.query
        var url = "${endpoint.scheme}://$authority:${endpoint.port}$path" +
            if (query != null) "?$query" else ""
        if (token.isNotBlank()) {
            val separator = if (url.contains('?')) '&' else '?'
            url += "$separator" +
                "token=${URLEncoder.encode(token, "UTF-8")}"
        }
        return url
    }

    /** Resolve the numeric host/port used by the UDP/TCP IMU transport. */
    fun hostPort(raw: String, defaultPort: Int): Pair<String, Int> {
        val endpoint = parse(raw, defaultPort)
        return endpoint.host to endpoint.port
    }

    /** A user-facing address without any pairing token or query string. */
    fun displayAddress(raw: String, defaultPort: Int): String {
        return try {
            parse(raw, defaultPort).let { endpoint ->
                endpoint.address
            }
        } catch (_: Exception) {
            raw.trim()
        }
    }

    fun isLoopback(raw: String): Boolean {
        val host = try {
            parse(raw, PairingProtocol.DEFAULT_CONTROL_PORT).host
        } catch (_: Exception) {
            fallbackHost(raw)
        }
        val normalized = host.lowercase()
        return normalized == "localhost" ||
            normalized == "::1" ||
            normalized == "0:0:0:0:0:0:0:1" ||
            isLoopbackIpv4(normalized)
    }

    private fun fallbackHost(raw: String): String {
        var text = raw.trim()
        val scheme = text.indexOf("://")
        if (scheme >= 0) {
            text = text.substring(scheme + 3)
        }
        text = text
            .substringBefore('/')
            .substringBefore('?')
            .substringBefore('#')
        val userInfoEnd = text.lastIndexOf('@')
        if (userInfoEnd >= 0) {
            text = text.substring(userInfoEnd + 1)
        }
        if (text.startsWith("[")) {
            return text.substring(1).substringBefore(']')
        }
        // A bare IPv6 literal contains at least two colons; a single colon
        // separates an IPv4/hostname from its port.
        return if (text.count { it == ':' } >= 2) text else text.substringBefore(':')
    }

    private fun isLoopbackIpv4(host: String): Boolean {
        val parts = host.split('.')
        if (parts.size != 4 || parts[0] != "127") return false
        return parts.all { part ->
            part.isNotEmpty() &&
                part.length <= 3 &&
                part.all { it in '0'..'9' } &&
                (part.toIntOrNull() ?: -1) in 0..255
        }
    }
}
