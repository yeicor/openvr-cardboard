"""LAN/USB discovery and mutual phone pairing server.

The phone finds a desktop by broadcasting a small JSON probe to UDP
``phone.discovery_port`` (default 39103) or by connecting to the same TCP port
and sending ``{"type":"discover"}``.  The TCP path also works through an ADB
reverse tunnel on ``127.0.0.1``.  Pair requests are forwarded to the desktop UI
for explicit approval and the confirmation code is shown on both ends.
"""

from __future__ import annotations

import hmac
import ipaddress
import json
import logging
import re
import secrets
import select
import socket
import struct
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

from .config import PhoneConfig
from .netutil import PacketRateLimiter
from .pairing import (
    MAX_ID_LENGTH,
    PAIR_PROTOCOL,
    PairingStore,
    auth_proof,
    confirm_proof,
    pairing_key,
    seal_token_with_key,
    valid_hex,
)

LOGGER = logging.getLogger(__name__)

MAX_LINE_BYTES = 16 * 1024
MAX_CLIENT_CONNECTIONS = 32
AUTH_RATE_HZ = 1.0
AUTH_BURST = 8.0
PairRequestHandler = Callable[["PairRequest"], bool]
EventCallback = Callable[[str, dict], None]

# ---------------------------------------------------------------------------
# Minimal mDNS / DNS-SD responder (stdlib only)
# ---------------------------------------------------------------------------
MDNS_GROUP = "224.0.0.251"
MDNS_PORT = 5353
MDNS_SERVICE = "_openvrcardboard._tcp"
MDNS_SERVICE_FQDN = MDNS_SERVICE + ".local."
DNS_TYPE_A = 1
DNS_TYPE_PTR = 12
DNS_TYPE_TXT = 16
DNS_TYPE_SRV = 33
DNS_TYPE_ANY = 255
DNS_CLASS_IN = 1
DNS_RECORD_TTL = 120


def _dns_encode_name(name: str) -> bytes:
    labels = [label for label in name.strip(".").split(".") if label]
    parts = bytearray()
    for label in labels:
        encoded = label.encode("utf-8")[:63]
        if not encoded:
            continue
        parts.append(len(encoded))
        parts.extend(encoded)
    parts.append(0)
    return bytes(parts)


def _dns_decode_name(data: bytes, offset: int) -> tuple[str, int]:
    """Decode a DNS name, following compression pointers."""
    labels: list[str] = []
    jumped = False
    end_offset = offset
    visited: set[int] = set()
    while offset < len(data):
        if offset in visited:
            raise ValueError("DNS compression pointer loop")
        visited.add(offset)
        length = data[offset]
        if length == 0:
            offset += 1
            if not jumped:
                end_offset = offset
            break
        if length & 0xC0 == 0xC0:
            if offset + 1 >= len(data):
                raise ValueError("truncated DNS pointer")
            pointer = ((length & 0x3F) << 8) | data[offset + 1]
            if not jumped:
                end_offset = offset + 2
                jumped = True
            offset = pointer
            continue
        if length & 0xC0:
            raise ValueError("unsupported DNS label type")
        offset += 1
        label = data[offset : offset + length].decode("utf-8", "replace")
        labels.append(label)
        offset += length
        if not jumped:
            end_offset = offset
    return ".".join(labels), end_offset


def _dns_record(
    name: str,
    record_type: int,
    rdata: bytes,
    ttl: int = DNS_RECORD_TTL,
    flush: bool = False,
) -> bytes:
    record_class = DNS_CLASS_IN | (0x8000 if flush else 0)
    return (
        _dns_encode_name(name)
        + struct.pack(">HHIH", record_type, record_class, int(ttl), len(rdata))
        + rdata
    )


def _txt_rdata(entries: dict[str, Any]) -> bytes:
    parts = bytearray()
    for key, value in entries.items():
        text = f"{key}={value}".encode("utf-8")
        if len(text) > 255:
            text = text[:255]
        parts.append(len(text))
        parts.extend(text)
    if not parts:
        parts.append(0)
    return bytes(parts)


def _local_ipv4_addresses() -> list[str]:
    addresses: list[str] = []
    seen: set[str] = set()

    def add(value: Any) -> None:
        if not isinstance(value, str):
            return
        try:
            parsed = ipaddress.IPv4Address(value)
        except ValueError:
            return
        text = str(parsed)
        if text in seen or text.startswith("127.") or text.startswith("169.254."):
            return
        seen.add(text)
        addresses.append(text)

    try:
        for info in socket.getaddrinfo(
            socket.gethostname(), None, socket.AF_INET, socket.SOCK_DGRAM
        ):
            add(info[4][0])
    except OSError:
        pass
    probe = None
    try:
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        # Connecting a UDP socket only asks the OS which source address it
        # would use for the LAN route; it sends no packets.
        probe.connect(("192.0.2.1", 9))
        add(probe.getsockname()[0])
    except OSError:
        pass
    finally:
        if probe is not None:
            try:
                probe.close()
            except OSError:
                pass
    if not addresses:
        addresses.append("127.0.0.1")
    return addresses


class MdnsResponder:
    """Advertise the desktop discovery service over multicast DNS.

    The responder answers PTR/SRV/TXT/A queries for
    ``_openvrcardboard._tcp.local`` and periodically announces the service so
    Android's ``NsdManager`` can find desktops without relying solely on UDP
    broadcast (which some networks and Wi-Fi isolates drop).  It is strictly
    best-effort: if mDNS multicast cannot be joined the rest of discovery
    keeps working.
    """

    def __init__(
        self,
        info_provider: Callable[[], dict],
        *,
        service: str = MDNS_SERVICE_FQDN,
        hostname: Optional[str] = None,
        port: int = MDNS_PORT,
        group: str = MDNS_GROUP,
        interval: float = 10.0,
        bind_host: str = "",
    ):
        self.info_provider = info_provider
        self.service = service.rstrip(".") + "."
        self.hostname = hostname
        self.requested_port = int(port)
        self.group = group
        self.interval = max(0.2, float(interval))
        self.bind_host = bind_host
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._lifecycle_lock = threading.RLock()
        self._socket: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._port = 0

    @property
    def running(self) -> bool:
        with self._lifecycle_lock:
            return self._running

    @property
    def port(self) -> int:
        return int(self._port)

    def _instance_name(self, info: dict) -> str:
        raw_name = str(info.get("desktop_name") or "Desktop")
        safe = re.sub(r"[^A-Za-z0-9 _.()-]", "-", raw_name).strip(" .-")
        if not safe:
            safe = "Desktop"
        desktop_id = re.sub(r"[^A-Za-z0-9]", "", str(info.get("desktop_id") or ""))
        if not desktop_id:
            desktop_id = f"{id(self):08x}"
        # Keep the friendly desktop name but append a short id so two
        # desktops with the same name do not overwrite each other's service.
        return f"{safe[:40]} ({desktop_id[:6]})"

    def _host_target(self, info: dict) -> str:
        if self.hostname:
            return self.hostname
        desktop_id = re.sub(r"[^A-Za-z0-9]", "", str(info.get("desktop_id") or ""))
        suffix = (desktop_id[:8] or f"{id(self):08x}").lower()
        return f"openvrcardboard-{suffix}.local."

    def _records(self, info: dict) -> tuple[list[str], list[bytes]]:  # noqa: C901
        service = self.service
        instance = f"{self._instance_name(info)}.{service}"
        host = self._host_target(info)
        port = int(info.get("control_port") or 39103)
        txt = {
            "desktop_id": info.get("desktop_id", ""),
            "desktop_name": info.get("desktop_name", "Desktop"),
            "protocol": info.get("protocol", 2),
            "control_port": port,
            "imu_port": int(info.get("imu_port") or 39101),
            "video_port": int(info.get("video_port") or 8765),
            "camera_port": int(info.get("camera_port") or 8766),
        }
        srv_data = struct.pack(">HHH", 0, 0, max(1, min(65535, port))) + _dns_encode_name(host)
        answers = [
            _dns_record(service, DNS_TYPE_PTR, _dns_encode_name(instance)),
            _dns_record(instance, DNS_TYPE_SRV, srv_data, flush=True),
            _dns_record(instance, DNS_TYPE_TXT, _txt_rdata(txt), flush=True),
        ]
        for address in _local_ipv4_addresses():
            try:
                rdata = socket.inet_aton(address)
            except OSError:
                continue
            answers.append(_dns_record(host, DNS_TYPE_A, rdata, flush=True))
        return [service, instance, host], answers

    def _build_response(
        self,
        query_id: int,
        *,
        include_service_enumeration: bool = False,
    ) -> bytes:
        info = self.info_provider()
        _names, answers = self._records(info)
        if include_service_enumeration:
            answers.append(
                _dns_record(
                    "_services._dns-sd._udp.local.",
                    DNS_TYPE_PTR,
                    _dns_encode_name(self.service),
                )
            )
        header = struct.pack(
            ">HHHHHH",
            query_id & 0xFFFF,
            0x8400,  # QR=1, AA=1
            0,
            len(answers),
            0,
            0,
        )
        return header + b"".join(answers)

    def _parse_questions(self, data: bytes) -> tuple[int, list[tuple[str, int]]]:
        if len(data) < 12:
            raise ValueError("short DNS message")
        query_id, flags, qdcount, _an, _ns, _ar = struct.unpack_from(">HHHHHH", data, 0)
        if flags & 0x8000:
            raise ValueError("DNS response, not a query")
        offset = 12
        questions: list[tuple[str, int]] = []
        for _ in range(min(int(qdcount), 32)):
            name, offset = _dns_decode_name(data, offset)
            if offset + 4 > len(data):
                raise ValueError("truncated DNS question")
            qtype, _qclass = struct.unpack_from(">HH", data, offset)
            offset += 4
            questions.append((name.rstrip(".").lower(), int(qtype)))
        return int(query_id), questions

    def _should_answer(self, questions: list[tuple[str, int]], info: dict) -> tuple[bool, bool]:
        service = self.service.rstrip(".").lower()
        instance = f"{self._instance_name(info)}.{service}".lower()
        host = self._host_target(info).rstrip(".").lower()
        enumeration = "_services._dns-sd._udp.local"
        enumeration_hit = False
        for name, qtype in questions:
            if qtype not in (
                DNS_TYPE_PTR,
                DNS_TYPE_SRV,
                DNS_TYPE_TXT,
                DNS_TYPE_A,
                DNS_TYPE_ANY,
            ):
                continue
            if name == enumeration and qtype in (DNS_TYPE_PTR, DNS_TYPE_ANY):
                enumeration_hit = True
                continue
            if name == service and qtype in (DNS_TYPE_PTR, DNS_TYPE_ANY):
                return True, False
            if name == instance and qtype in (
                DNS_TYPE_SRV,
                DNS_TYPE_TXT,
                DNS_TYPE_ANY,
            ):
                return True, False
            if name == host and qtype in (DNS_TYPE_A, DNS_TYPE_ANY):
                return True, False
        return enumeration_hit, enumeration_hit

    def _open_socket(self) -> socket.socket:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if hasattr(socket, "SO_REUSEPORT"):
                try:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
                except OSError:
                    pass
            sock.bind((self.bind_host, self.requested_port))
            if self.group:
                try:
                    membership = socket.inet_aton(self.group) + socket.inet_aton(
                        "0.0.0.0"
                    )
                    sock.setsockopt(
                        socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, membership
                    )
                except OSError as exc:
                    # Unicast queries on the bound port still work even when
                    # the container/network refuses multicast membership.
                    LOGGER.debug("mDNS multicast join failed: %s", exc)
                try:
                    sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 255)
                    sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_LOOP, 1)
                except OSError:
                    pass
            sock.settimeout(0.2)
        except Exception:
            try:
                sock.close()
            except OSError:
                pass
            raise
        return sock

    def start(self) -> None:
        with self._lifecycle_lock:
            if self._running:
                return
            sock = self._open_socket()
            self._socket = sock
            self._port = int(sock.getsockname()[1])
            self._stop.clear()
            self._running = True
            thread = threading.Thread(
                target=self._loop,
                name="openvrcardboard-mdns",
                daemon=True,
            )
            self._thread = thread
            try:
                thread.start()
            except BaseException:
                self._running = False
                self._socket = None
                self._thread = None
                self._stop.set()
                try:
                    sock.close()
                except OSError:
                    pass
                raise
        LOGGER.info(
            "mDNS discovery advertising %s on port %d",
            self.service,
            self._port,
        )

    def stop(self) -> None:
        with self._lifecycle_lock:
            self._running = False
            self._stop.set()
            sock = self._socket
            self._socket = None
            thread = self._thread
            self._thread = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)

    def _send_announcement(self) -> None:
        sock = self._socket
        if sock is None:
            return
        try:
            packet = self._build_response(0)
        except Exception:
            LOGGER.debug("could not build mDNS announcement", exc_info=True)
            return
        targets: list[tuple[str, int]]
        if self.group:
            targets = [(self.group, self._port)]
        else:
            targets = []
        for address, port in targets:
            try:
                sock.sendto(packet, (address, port))
            except OSError:
                pass

    def _loop(self) -> None:
        last_announce = 0.0
        try:
            while not self._stop.is_set():
                now = time.monotonic()
                if now - last_announce >= self.interval:
                    self._send_announcement()
                    last_announce = now
                sock = self._socket
                if sock is None:
                    break
                try:
                    readable, _, _ = select.select([sock], [], [], 0.2)
                except (OSError, ValueError):
                    break
                if not readable:
                    continue
                try:
                    data, address = sock.recvfrom(4096)
                except socket.timeout:
                    continue
                except OSError:
                    if self._stop.is_set():
                        break
                    continue
                try:
                    query_id, questions = self._parse_questions(data)
                except (ValueError, IndexError):
                    continue
                if not questions:
                    continue
                try:
                    info = self.info_provider()
                    should_answer, enumeration = self._should_answer(questions, info)
                    if not should_answer:
                        continue
                    response = self._build_response(
                        query_id, include_service_enumeration=enumeration
                    )
                except Exception:
                    LOGGER.debug("failed to answer mDNS query", exc_info=True)
                    continue
                source_host = str(address[0])
                source_port = int(address[1])
                try:
                    is_loopback = source_host.startswith("127.") or source_host == "::1"
                    if is_loopback or source_port != self._port:
                        sock.sendto(response, address)
                    elif self.group:
                        sock.sendto(response, (self.group, self._port))
                    else:
                        sock.sendto(response, address)
                except OSError:
                    pass
        finally:
            with self._lifecycle_lock:
                if self._thread is threading.current_thread():
                    self._running = False
                    self._thread = None


@dataclass(slots=True)
class PairRequest:
    phone_id: str
    phone_name: str
    code: str
    address: str


def _clean_text(value: object, limit: int = MAX_ID_LENGTH) -> str:
    if not isinstance(value, str):
        return ""
    text = value.strip()
    if not text or len(text) > limit or "\n" in text or "\r" in text:
        return ""
    return text


def _send_json(connection: socket.socket, payload: dict) -> None:
    connection.sendall(
        (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
    )


class _LineReader:
    """Buffered newline-delimited JSON reader for one TCP connection.

    Reading in 4 KiB chunks instead of one byte at a time cuts syscalls by
    three orders of magnitude on discovery/pairing while preserving any extra
    bytes already received for a following request on the same connection.
    """

    def __init__(self, connection: socket.socket):
        self.connection = connection
        self._buffer = bytearray()

    def read_line(
        self, timeout: float, max_bytes: int = MAX_LINE_BYTES
    ) -> Optional[dict]:
        if max_bytes <= 0:
            return None
        deadline = time.monotonic() + max(0.001, float(timeout))
        while True:
            newline = self._buffer.find(b"\n")
            if newline >= 0:
                if newline > max_bytes:
                    return None
                line = bytes(self._buffer[:newline])
                del self._buffer[: newline + 1]
                try:
                    payload = json.loads(line.decode("utf-8"))
                except (ValueError, UnicodeDecodeError):
                    return None
                return payload if isinstance(payload, dict) else None
            if len(self._buffer) > max_bytes:
                return None
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return None
            self.connection.settimeout(remaining)
            try:
                chunk = self.connection.recv(4096)
            except socket.timeout:
                return None
            except OSError:
                return None
            if not chunk:
                return None
            self._buffer.extend(chunk)


def _read_json_line(connection: socket.socket, timeout: float) -> Optional[dict]:
    """Read one JSON line from a fresh connection reader."""
    return _LineReader(connection).read_line(timeout)


class PhoneDiscoveryServer:
    """UDP discovery responder plus TCP discover/auth/pairing endpoint."""

    def __init__(
        self,
        config: PhoneConfig,
        store: PairingStore,
        token_registry: Any = None,
        on_pair_request: Optional[PairRequestHandler] = None,
        on_peers_changed: Optional[Callable[[], None]] = None,
        on_event: Optional[EventCallback] = None,
        host: str = "0.0.0.0",
        max_clients: int = MAX_CLIENT_CONNECTIONS,
        mdns_enabled: bool = True,
        mdns_port: int = MDNS_PORT,
        mdns_group: str = MDNS_GROUP,
        mdns_interval: float = 10.0,
    ):
        self.config = config
        self.store = store
        self.token_registry = token_registry
        self.on_pair_request = on_pair_request
        self.on_peers_changed = on_peers_changed
        self.on_event = on_event
        self.host = host
        self.requested_port = int(getattr(config, "discovery_port", 39103))
        self.max_clients = max(1, int(max_clients))
        self.mdns_enabled = bool(mdns_enabled)
        self.mdns_port = int(mdns_port)
        self.mdns_group = str(mdns_group or "")
        self.mdns_interval = float(mdns_interval)

        self._lock = threading.RLock()
        self._lifecycle_lock = threading.RLock()
        self._running = False
        self._stop = threading.Event()
        self._udp_socket: Optional[socket.socket] = None
        self._tcp_socket: Optional[socket.socket] = None
        self._udp_thread: Optional[threading.Thread] = None
        self._tcp_thread: Optional[threading.Thread] = None
        self._mdns: Optional[MdnsResponder] = None
        self._clients: set[socket.socket] = set()
        self._client_threads: list[threading.Thread] = []
        self._udp_port = 0
        self._tcp_port = 0
        self._udp_limiter = PacketRateLimiter(rate_hz=80.0, burst=80.0)
        self._pair_limiter = PacketRateLimiter(rate_hz=0.5, burst=4.0)
        self._auth_limiter = PacketRateLimiter(
            rate_hz=AUTH_RATE_HZ, burst=AUTH_BURST
        )
        self._limiter_lock = threading.Lock()
        self._pairing_lock = threading.Lock()
        self._pending_confirm_lock = threading.Lock()
        self._pending_confirms: dict[str, dict] = {}

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    @property
    def running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def local_port(self) -> int:
        return int(self._tcp_port or self.requested_port)

    @property
    def udp_port(self) -> int:
        return int(self._udp_port)

    @property
    def control_port(self) -> int:
        return int(self._tcp_port)

    def set_pair_request_handler(self, handler: Optional[PairRequestHandler]) -> None:
        self.on_pair_request = handler

    @property
    def mdns(self) -> Optional[MdnsResponder]:
        with self._lock:
            return self._mdns

    @property
    def mdns_running(self) -> bool:
        responder = self.mdns
        return bool(responder is not None and responder.running)

    def start(self) -> None:
        with self._lifecycle_lock:
            self._start_locked()

    def _start_locked(self) -> None:
        started: list[threading.Thread] = []
        failure: Optional[BaseException] = None
        with self._lock:
            if self._running:
                return
            self._stop.clear()
            udp: Optional[socket.socket] = None
            tcp: Optional[socket.socket] = None
            try:
                tcp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                tcp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                tcp.bind((self.host, self.requested_port))
                tcp.listen(8)
                tcp.settimeout(0.2)
                port = int(tcp.getsockname()[1])

                udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                if hasattr(socket, "SO_REUSEADDR"):
                    udp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                # A configured port is shared deliberately by discovery TCP
                # and UDP.  For port 0, let the OS pick the UDP port
                # independently: the TCP ephemeral port it just assigned can
                # already belong to an unrelated UDP socket.
                udp.bind((self.host, 0 if self.requested_port == 0 else port))
                udp.setblocking(False)
                self._tcp_socket = tcp
                self._udp_socket = udp
                self._tcp_port = port
                self._udp_port = int(udp.getsockname()[1])
                self._running = True
                self._udp_thread = threading.Thread(
                    target=self._udp_loop,
                    name="openvrcardboard-discovery-udp",
                    daemon=True,
                )
                self._tcp_thread = threading.Thread(
                    target=self._tcp_loop,
                    name="openvrcardboard-discovery-tcp",
                    daemon=True,
                )
                self._udp_thread.start()
                started.append(self._udp_thread)
                self._tcp_thread.start()
                started.append(self._tcp_thread)
                if self.mdns_enabled and self.mdns_group:
                    responder = MdnsResponder(
                        lambda: self.desktop_info(""),
                        port=self.mdns_port,
                        group=self.mdns_group,
                        interval=self.mdns_interval,
                    )
                    try:
                        responder.start()
                    except Exception as exc:
                        LOGGER.debug(
                            "mDNS advertisement unavailable on port %s: %s",
                            self.mdns_port,
                            exc,
                        )
                        try:
                            responder.stop()
                        except Exception:
                            pass
                    else:
                        self._mdns = responder
            except BaseException as exc:
                failure = exc
                self._running = False
                self._stop.set()
                self._udp_socket = None
                self._tcp_socket = None
                self._udp_thread = None
                self._tcp_thread = None
                failed_mdns = self._mdns
                self._mdns = None
                if failed_mdns is not None:
                    try:
                        failed_mdns.stop()
                    except Exception:
                        pass
                for sock in (udp, tcp):
                    if sock is not None:
                        try:
                            sock.close()
                        except OSError:
                            pass
        if failure is not None:
            for thread in started:
                if thread is not threading.current_thread():
                    thread.join(timeout=1.0)
            raise failure
        LOGGER.info(
            "phone discovery listening on UDP %s:%d and TCP %s:%d (desktop %s)",
            self.host,
            self._udp_port,
            self.host,
            self._tcp_port,
            self.store.desktop_id[:8],
        )

    def stop(self) -> None:
        with self._lifecycle_lock:
            self._stop_locked()

    def _stop_locked(self) -> None:
        with self._lock:
            if not self._running and self._udp_socket is None and self._tcp_socket is None:
                return
            self._running = False
            self._stop.set()
            udp, tcp = self._udp_socket, self._tcp_socket
            self._udp_socket = None
            self._tcp_socket = None
            clients = list(self._clients)
            self._clients.clear()
            threads = [self._udp_thread, self._tcp_thread]
            threads.extend(self._client_threads)
            self._udp_thread = None
            self._tcp_thread = None
            self._client_threads = []
            mdns = self._mdns
            self._mdns = None
        if mdns is not None:
            try:
                mdns.stop()
            except Exception:
                LOGGER.debug("mDNS responder stop failed", exc_info=True)
        for sock in [udp, tcp, *clients]:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
        for thread in threads:
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=1.0)
        LOGGER.info("phone discovery stopped")

    def __enter__(self) -> "PhoneDiscoveryServer":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------
    def desktop_info(self, phone_id: str = "") -> dict:
        return {
            "type": "desktop_info",
            "protocol": PAIR_PROTOCOL,
            "desktop_id": self.store.desktop_id,
            "desktop_name": self.store.desktop_name,
            "control_port": int(self._tcp_port or self.requested_port),
            "imu_port": int(self.config.imu_port),
            "video_port": int(self.config.video_port),
            "camera_port": int(self.config.camera_port),
            "paired": bool(phone_id and self.store.is_paired(phone_id)),
        }

    def _udp_loop(self) -> None:
        while not self._stop.is_set():
            sock = self._udp_socket
            if sock is None:
                break
            try:
                readable, _, _ = select.select([sock], [], [], 0.2)
            except (OSError, ValueError):
                break
            if not readable:
                continue
            try:
                data, address = sock.recvfrom(4096)
            except socket.timeout:
                continue
            except BlockingIOError:
                continue
            except ConnectionResetError:
                # Windows reports ICMP port-unreachable from an earlier
                # reply as a reset on the next receive; keep serving.
                continue
            except OSError:
                break
            with self._limiter_lock:
                allowed = self._udp_limiter.allow(address[0])
            if not allowed:
                continue
            try:
                payload = json.loads(data.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                continue
            if not isinstance(payload, dict):
                continue
            if payload.get("type") != "ovrc_discover":
                continue
            if payload.get("protocol") != PAIR_PROTOCOL:
                continue
            phone_id = _clean_text(payload.get("phone_id"))
            reply = self.desktop_info(phone_id)
            try:
                sock.sendto(
                    json.dumps(reply, separators=(",", ":")).encode("utf-8"),
                    address,
                )
            except OSError:
                pass

    # ------------------------------------------------------------------
    # TCP control
    # ------------------------------------------------------------------
    def _tcp_loop(self) -> None:
        while not self._stop.is_set():
            sock = self._tcp_socket
            if sock is None:
                break
            try:
                connection, address = sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with self._lock:
                # stop() may have run while accept() was blocked. Never
                # launch a handler for a connection accepted after teardown:
                # stop() has already snapshotted the socket/thread lists.
                if self._stop.is_set() or not self._running:
                    try:
                        connection.close()
                    except OSError:
                        pass
                    break
                self._client_threads = [
                    t for t in self._client_threads if t.is_alive()
                ]
                if len(self._client_threads) >= self.max_clients:
                    LOGGER.debug(
                        "refusing discovery connection from %s: client limit reached",
                        address[0],
                    )
                    try:
                        connection.close()
                    except OSError:
                        pass
                    continue
                thread = threading.Thread(
                    target=self._handle_client,
                    args=(connection, address),
                    name="openvrcardboard-discovery-client",
                    daemon=True,
                )
                self._clients.add(connection)
                self._client_threads.append(thread)
                try:
                    # Start the handler before releasing the lifecycle lock so
                    # stop() can never snapshot and join an unstarted thread.
                    thread.start()
                except BaseException:
                    self._client_threads.remove(thread)
                    self._clients.discard(connection)
                    try:
                        connection.close()
                    except OSError:
                        pass
                    LOGGER.exception(
                        "could not start discovery client handler for %s", address
                    )

    def _handle_client(self, connection: socket.socket, address: tuple) -> None:
        peer = f"{address[0]}:{address[1]}"
        try:
            connection.settimeout(5.0)
            reader = _LineReader(connection)
            payload = reader.read_line(5.0)
            if payload is None:
                return
            kind = payload.get("type")
            if kind == "discover":
                phone_id = _clean_text(payload.get("phone_id"))
                _send_json(connection, self.desktop_info(phone_id))
                return
            if kind == "auth":
                self._handle_auth(connection, payload, peer, address[0])
                return
            if kind == "pair_request":
                self._handle_pair_request(connection, payload, address, reader)
                return
            _send_json(connection, {"type": "error", "message": "unknown request"})
        except OSError as exc:
            LOGGER.debug("discovery control connection from %s failed: %s", peer, exc)
        finally:
            with self._lock:
                self._clients.discard(connection)
            try:
                connection.close()
            except OSError:
                pass

    def _handle_auth(
        self,
        connection: socket.socket,
        payload: dict,
        peer: str,
        source: str = "",
    ) -> None:
        with self._limiter_lock:
            allowed = self._auth_limiter.allow(source or peer)
        if not allowed:
            _send_json(
                connection,
                {"type": "error", "message": "too many authentication attempts"},
            )
            return
        phone_id = _clean_text(payload.get("phone_id"))
        desktop_id = _clean_text(payload.get("desktop_id"))
        nonce = payload.get("nonce")
        proof = payload.get("proof")
        info = self.desktop_info(phone_id)
        entry = self.store.peer(phone_id) if phone_id else None
        if (
            entry is None
            or desktop_id != self.store.desktop_id
            or not valid_hex(nonce, 16, 128)
            or not isinstance(proof, str)
            or not proof.isascii()
        ):
            _send_json(
                connection,
                {
                    "type": "pair_required",
                    "protocol": PAIR_PROTOCOL,
                    "desktop_id": self.store.desktop_id,
                    "desktop_name": self.store.desktop_name,
                    "control_port": info["control_port"],
                },
            )
            return
        expected = auth_proof(entry["token"], phone_id, desktop_id, str(nonce))
        if not hmac.compare_digest(expected, proof):
            _send_json(
                connection,
                {
                    "type": "pair_required",
                    "protocol": PAIR_PROTOCOL,
                    "desktop_id": self.store.desktop_id,
                    "desktop_name": self.store.desktop_name,
                    "control_port": info["control_port"],
                },
            )
            return
        info["type"] = "auth_ok"
        _send_json(connection, info)
        self._event(
            f"phone {entry.get('name') or phone_id[:8]} authenticated from {peer}",
            {"event": "auth", "phone_id": phone_id, "address": peer},
        )

    def _handle_pair_request(
        self,
        connection: socket.socket,
        payload: dict,
        address: tuple,
        reader: Optional[_LineReader] = None,
    ) -> None:
        peer = f"{address[0]}:{address[1]}"
        with self._limiter_lock:
            allowed = self._pair_limiter.allow(address[0])
        if not allowed:
            _send_json(connection, {"type": "error", "message": "too many pairing requests"})
            return
        phone_id = _clean_text(payload.get("phone_id"))
        phone_name = _clean_text(payload.get("phone_name"), limit=96) or "Phone"
        desktop_id = _clean_text(payload.get("desktop_id"))
        nonce = payload.get("nonce")
        code = payload.get("code")
        if (
            not phone_id
            or not desktop_id
            or desktop_id != self.store.desktop_id
            or not isinstance(code, str)
            or len(code) != 6
            or not code.isascii()
            or not code.isdigit()
            or not valid_hex(nonce, 32, 64)
        ):
            _send_json(connection, {"type": "error", "message": "invalid pairing request"})
            return
        if not self._pairing_lock.acquire(blocking=False):
            _send_json(connection, {"type": "pair_busy", "message": "another pairing is in progress"})
            return
        try:
            request = PairRequest(
                phone_id=phone_id,
                phone_name=phone_name,
                code=code,
                address=peer,
            )
            LOGGER.info(
                "pairing request from %s (%s), code %s", phone_name, peer, code
            )
            allowed = False
            handler = self.on_pair_request
            if handler is not None:
                try:
                    allowed = bool(handler(request))
                except Exception:
                    LOGGER.exception("pairing approval handler failed")
                    allowed = False
            if not allowed:
                _send_json(connection, {"type": "pair_denied", "message": "pairing declined"})
                self._event(
                    f"pairing request from {phone_name} was declined",
                    {"event": "pair_denied", "phone_id": phone_id, "address": peer},
                )
                return

            token = secrets.token_hex(32)
            nonce2 = secrets.token_hex(16)
            nonce_text = str(nonce)
            key = pairing_key(code, nonce_text)
            cipher_hex, proof = seal_token_with_key(
                key,
                token,
                nonce_text,
                nonce2,
                phone_id,
                self.store.desktop_id,
            )
            _send_json(
                connection,
                {
                    "type": "pair_response",
                    "protocol": PAIR_PROTOCOL,
                    "desktop_id": self.store.desktop_id,
                    "desktop_name": self.store.desktop_name,
                    "nonce": nonce2,
                    "token": cipher_hex,
                    "proof": proof,
                },
            )
            if reader is None:
                confirm = _read_json_line(connection, 12.0)
            else:
                confirm = reader.read_line(12.0)
            expected = confirm_proof(
                key,
                phone_id,
                self.store.desktop_id,
                nonce_text,
                nonce2,
            )
            supplied = confirm.get("proof") if isinstance(confirm, dict) else None
            if (
                not isinstance(confirm, dict)
                or confirm.get("type") != "pair_confirm"
                or not isinstance(supplied, str)
                or not supplied.isascii()
                or not hmac.compare_digest(expected, supplied)
            ):
                _send_json(connection, {"type": "pair_denied", "message": "pairing not confirmed"})
                return
            self.store.add_peer(phone_id, phone_name, token)
            if self.on_peers_changed is not None:
                try:
                    self.on_peers_changed()
                except Exception:
                    LOGGER.exception("could not refresh phone tokens")
            if self.token_registry is not None:
                # The store is authoritative: a concurrent clear or re-pair
                # must not leave removed tokens accepted through a stale list.
                self.token_registry.update(self.store.all_tokens())
            _send_json(
                connection,
                {
                    **self.desktop_info(phone_id),
                    "type": "pair_ok",
                    "protocol": PAIR_PROTOCOL,
                },
            )
            LOGGER.info("paired with %s (%s)", phone_name, peer)
            self._event(
                f"paired with {phone_name}",
                {
                    "event": "paired",
                    "phone_id": phone_id,
                    "phone_name": phone_name,
                    "address": peer,
                },
            )
        finally:
            self._pairing_lock.release()

    def _event(self, message: str, detail: dict) -> None:
        LOGGER.info(message)
        handler = self.on_event
        if handler is not None:
            try:
                handler(message, detail)
            except Exception:
                LOGGER.exception("phone discovery event handler failed")
