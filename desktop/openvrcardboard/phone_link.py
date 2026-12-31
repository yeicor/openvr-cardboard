"""Phone IMU receiver and clock-synchronisation responder.

The Android app streams rotation-vector, gyroscope and linear-acceleration
samples over UDP. This module validates and orders those samples, keeps the
latest one for the pose composer and answers TIME_PING packets so the phone can
estimate the desktop clock offset.
"""

from __future__ import annotations

import logging
import math
import os
import select
import socket
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass
from itertools import islice
from typing import Callable, Iterable, NamedTuple, Optional

import numpy as np

from .mathutil import normalize
from .netutil import PacketRateLimiter
from .pairing import TokenRegistry
from .protocol import (
    PacketType,
    PhoneImuPacket,
    ProtocolError,
    pack_time_pong,
    parse_packet,
)
from .types import PhoneSample

LOGGER = logging.getLogger(__name__)

SampleCallback = Callable[[PhoneSample], None]


class _ValidatedImu(NamedTuple):
    sequence: int
    timestamp: float
    quaternion: np.ndarray
    gyroscope: np.ndarray
    acceleration: np.ndarray
    accuracy: int
    screen_rotation: int


@dataclass(slots=True)
class PhoneImuStats:
    running: bool = False
    address: str = ""
    last_seen: float = 0.0
    age_s: float = 0.0
    rate_hz: float = 0.0
    samples: int = 0
    parse_errors: int = 0
    auth_failures: int = 0
    pings: int = 0
    last_accuracy: int = 0
    last_sequence: int = 0
    screen_rotation: int = 0
    accurate: bool = False
    clock_offset_ms: float = 0.0
    dropped_samples: int = 0
    buffered_samples: int = 0
    rate_limited: int = 0

    @property
    def connected(self) -> bool:
        return self.address != "" and self.age_s <= 2.0


class PhoneImuReceiver:
    """UDP server for phone IMU and clock-sync packets."""

    # Bound the per-connection TCP worker threads (used through adb reverse).
    MAX_TCP_CLIENTS = 8

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 39101,
        on_sample: Optional[SampleCallback] = None,
        token_registry: Optional[TokenRegistry] = None,
        socket_factory: Callable[..., socket.socket] = socket.socket,
        tcp: bool = False,
    ):
        self.host = host
        self.port = int(port)
        self.on_sample = on_sample
        self._token_registry = token_registry or TokenRegistry()
        self._socket_factory = socket_factory
        self._socket = self._open_socket()
        self._tcp_enabled = bool(tcp)
        self._tcp_socket: Optional[socket.socket] = None
        self._tcp_thread: Optional[threading.Thread] = None
        self._flush_thread: Optional[threading.Thread] = None
        self._tcp_clients: set[socket.socket] = set()
        self._tcp_clients_lock = threading.Lock()
        if self._tcp_enabled:
            self._tcp_socket = self._open_tcp_socket()

        self._stop = threading.Event()
        self._lifecycle_lock = threading.RLock()
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._lock = threading.Lock()

        self._latest: Optional[PhoneSample] = None
        self._address = ""
        self._last_sequence: Optional[int] = None
        self._last_received = 0.0
        self._rate_hz = 0.0
        self._samples = 0
        self._parse_errors = 0
        self._auth_failures = 0
        self._pings = 0
        self._last_accuracy = 0
        self._screen_rotation = 0

        # Phone-to-desktop clock offset.  The minimum observed one-way delay
        # (receive time minus phone timestamp) is the best estimate short of a
        # hardware clock: every observed value is offset plus queueing delay,
        # so the smallest value is closest to the true offset.
        self._clock_offset: Optional[float] = None
        self._clock_candidates: deque[float] = deque(maxlen=256)
        # Monotonic queue of (candidate, append_index) for the rolling-window
        # minimum, so accepting a sample is O(1) instead of scanning 256 items.
        self._clock_minima: deque[tuple[float, int]] = deque()
        self._clock_next_index = 0
        # A one-sample reorder buffer lets a packet that overtook its
        # neighbour on the network be emitted in sensor order.  The timeout
        # flushes the last sample of a burst so a stopped stream leaves one
        # final pose available.
        self._reorder_samples = 1
        self._reorder_deadline_s = 0.020
        self._pending: list[PhoneSample] = []
        self._last_emitted_timestamp = 0.0
        self._dropped_samples = 0
        # IMU streams top out near 500 Hz; anything above this is a flood.
        self._limiter = PacketRateLimiter(rate_hz=2000.0)

    def _open_socket(self) -> socket.socket:
        sock = self._socket_factory(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            if os.name != "nt":
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((self.host, self.port))
            sock.setblocking(False)
        except Exception:
            try:
                sock.close()
            except OSError:
                pass
            raise
        return sock

    def _open_tcp_socket(self) -> socket.socket:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            if os.name != "nt":
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            # A configured port is shared with UDP (for adb reverse), but an
            # ephemeral UDP port may already be used by an unrelated TCP socket,
            # so let the OS pick a separate TCP port when port=0.
            sock.bind((self.host, self.port))
            sock.listen(8)
            sock.settimeout(0.2)
        except Exception:
            try:
                sock.close()
            except OSError:
                pass
            try:
                self._socket.close()
            except OSError:
                pass
            raise
        return sock

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    @property
    def local_port(self) -> int:
        try:
            return int(self._socket.getsockname()[1])
        except OSError:
            return 0

    @property
    def tcp_port(self) -> int:
        sock = self._tcp_socket
        if sock is None:
            return 0
        try:
            return int(sock.getsockname()[1])
        except OSError:
            return 0

    @property
    def running(self) -> bool:
        return self._running

    def start(self) -> None:
        with self._lifecycle_lock:
            self._start_locked()

    def _start_locked(self) -> None:
        if self._running:
            return
        if self._socket.fileno() < 0:
            self._socket = self._open_socket()
            if self._tcp_enabled:
                self._tcp_socket = self._open_tcp_socket()
        self._running = True
        self._stop.clear()
        started: list[threading.Thread] = []
        try:
            receive_thread = threading.Thread(
                target=self._receive_loop,
                name="openvrcardboard-phone-imu",
                daemon=True,
            )
            self._thread = receive_thread
            receive_thread.start()
            started.append(receive_thread)
            if self._tcp_enabled and self._tcp_socket is not None:
                tcp_thread = threading.Thread(
                    target=self._tcp_accept_loop,
                    name="openvrcardboard-phone-imu-tcp",
                    daemon=True,
                )
                self._tcp_thread = tcp_thread
                tcp_thread.start()
                started.append(tcp_thread)
                flush_thread = threading.Thread(
                    target=self._flush_loop,
                    name="openvrcardboard-phone-imu-flush",
                    daemon=True,
                )
                self._flush_thread = flush_thread
                flush_thread.start()
                started.append(flush_thread)
        except BaseException:
            self._running = False
            self._stop.set()
            for thread in started:
                if thread is not threading.current_thread() and thread.is_alive():
                    thread.join(timeout=1.0)
            self._thread = None
            self._tcp_thread = None
            self._flush_thread = None
            raise
        LOGGER.info("phone IMU listening on %s:%d", self.host, self.local_port)

    def stop(self) -> None:
        with self._lifecycle_lock:
            self._stop_locked()

    def _stop_locked(self) -> None:
        was_running = self._running
        self._running = False
        self._stop.set()
        tcp_socket = self._tcp_socket
        self._tcp_socket = None
        if tcp_socket is not None:
            try:
                tcp_socket.close()
            except OSError:
                pass
        with self._tcp_clients_lock:
            clients = list(self._tcp_clients)
            self._tcp_clients.clear()
        for client in clients:
            try:
                client.close()
            except OSError:
                pass
        for thread in (self._thread, self._tcp_thread, self._flush_thread):
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=1.0)
        self._thread = None
        self._tcp_thread = None
        self._flush_thread = None
        try:
            self._socket.close()
        except OSError:
            pass
        if was_running:
            LOGGER.info("phone IMU receiver stopped")

    def __enter__(self) -> "PhoneImuReceiver":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    def _receive_loop(self) -> None:
        while not self._stop.is_set():
            pending_deadline = self._pending_deadline()
            if pending_deadline is None:
                timeout = 0.05
            else:
                timeout = min(0.05, max(0.0, pending_deadline - time.monotonic()))
            try:
                readable, _, _ = select.select([self._socket], [], [], timeout)
            except (OSError, ValueError):
                break
            now = time.monotonic()
            if pending_deadline is not None:
                self.flush(now)
            if not readable:
                continue
            # Bound the work done per iteration so a flood cannot delay the
            # reorder flush or make stop() wait for an unbounded queue.
            for _ in range(32):
                try:
                    data, address = self._socket.recvfrom(4096)
                except BlockingIOError:
                    break
                except OSError as exc:
                    if self._stop.is_set():
                        break
                    LOGGER.debug("phone IMU receive failed: %s", exc)
                    break
                stamp = time.monotonic()
                if not self._limiter.allow(address, stamp):
                    continue
                self.handle_datagram(data, address, stamp)

    # ------------------------------------------------------------------
    # Framed TCP transport (used through adb reverse over USB)
    # ------------------------------------------------------------------
    def _tcp_accept_loop(self) -> None:
        while not self._stop.is_set():
            sock = self._tcp_socket
            if sock is None:
                break
            try:
                connection, _address = sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with self._tcp_clients_lock:
                if len(self._tcp_clients) >= self.MAX_TCP_CLIENTS:
                    rejected = True
                else:
                    rejected = False
                    self._tcp_clients.add(connection)
            if rejected:
                try:
                    connection.close()
                except OSError:
                    pass
                LOGGER.debug("rejecting phone IMU TCP client: connection limit reached")
                continue
            try:
                connection.settimeout(0.5)
                try:
                    connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass
                threading.Thread(
                    target=self._tcp_client_loop,
                    args=(connection,),
                    name="openvrcardboard-phone-imu-tcp-client",
                    daemon=True,
                ).start()
            except Exception:
                with self._tcp_clients_lock:
                    self._tcp_clients.discard(connection)
                try:
                    connection.close()
                except OSError:
                    pass
                LOGGER.exception(
                    "could not start phone IMU TCP client handler for %s", _address
                )

    def _tcp_client_loop(self, connection: socket.socket) -> None:
        try:
            address = connection.getpeername()
        except OSError:
            address = ("127.0.0.1", 0)
        send_lock = threading.Lock()

        def reply(packet: bytes) -> None:
            frame = len(packet).to_bytes(4, "big") + packet
            with send_lock:
                connection.sendall(frame)

        buffer = bytearray()
        unpack_length = struct.Struct(">I").unpack_from
        try:
            while not self._stop.is_set():
                try:
                    chunk = connection.recv(65536)
                except socket.timeout:
                    continue
                except OSError:
                    break
                if not chunk:
                    break
                buffer.extend(chunk)
                # Parse complete frames from a persistent buffer so a read
                # timeout in the middle of a frame keeps partial bytes. Advance
                # an offset through the chunk and compact the buffer once, so a
                # chunk containing many frames does not repeatedly shift the
                # whole tail in memory.
                offset = 0
                buffer_len = len(buffer)
                while buffer_len - offset >= 4:
                    length = unpack_length(buffer, offset)[0]
                    if length <= 0 or length > 4096:
                        return
                    frame_end = offset + 4 + length
                    if frame_end > buffer_len:
                        break
                    data = bytes(buffer[offset + 4 : frame_end])
                    offset = frame_end
                    now = time.monotonic()
                    if not self._limiter.allow(address, now):
                        continue
                    self.handle_datagram(data, address, now, reply=reply)
                if offset:
                    del buffer[:offset]
        except OSError:
            pass
        finally:
            with self._tcp_clients_lock:
                self._tcp_clients.discard(connection)
            try:
                connection.close()
            except OSError:
                pass

    def _flush_loop(self) -> None:
        while not self._stop.wait(0.01):
            self.flush()

    # ------------------------------------------------------------------
    # Datagram handling
    # ------------------------------------------------------------------
    def handle_datagram(
        self,
        data: bytes,
        address,
        now: Optional[float] = None,
        reply: Optional[Callable[[bytes], None]] = None,
    ) -> bool:
        """Process one datagram. Returns True when a sample was accepted."""
        now = time.monotonic() if now is None else float(now)
        try:
            kind, payload = parse_packet(data)
        except ProtocolError as exc:
            with self._lock:
                self._parse_errors += 1
            LOGGER.debug("ignoring malformed phone packet from %s: %s", address, exc)
            return False

        if not self._authorized(payload):
            with self._lock:
                self._auth_failures += 1
            LOGGER.debug("ignoring unauthenticated phone packet from %s", address)
            return False

        if kind == PacketType.TIME_PING:
            with self._lock:
                self._pings += 1
            # The client timestamp uses the phone's monotonic clock, so a ping
            # that waits in the socket queue only overestimates the offset.
            # Only the active phone (or the first sender before a stream is
            # active) may update the shared clock window; another authenticated
            # device must not overwrite the active phone's offset.
            self._note_clock_candidate(
                now - payload.client_time, self._source_address(address)
            )
            pong = pack_time_pong(payload.sequence, payload.client_time, now)
            if reply is not None:
                try:
                    reply(pong)
                except OSError as exc:
                    LOGGER.debug("could not send TIME_PONG to %s: %s", address, exc)
            else:
                try:
                    self._socket.sendto(pong, address)
                except OSError as exc:
                    LOGGER.debug("could not send TIME_PONG to %s: %s", address, exc)
            return False

        if kind != PacketType.IMU:
            LOGGER.debug("ignoring unexpected phone packet type %s", kind)
            return False

        validated = self._validate_imu_payload(payload, address)
        if validated is None:
            return False

        emitted: list[PhoneSample] = []
        source = self._source_address(address)
        with self._lock:
            source_changed = source != self._address
            # Validate everything that depends on the source's clock before
            # replacing the current phone's state.  A malformed or stale packet
            # from another address must not reset a working stream.
            base_offset = None if source_changed else self._clock_offset
            new_offset: Optional[float] = None
            candidate: Optional[float] = None
            reset_clock_window = False
            if validated.timestamp > 0.0:
                raw_candidate = now - validated.timestamp
                if math.isfinite(raw_candidate):
                    candidate = raw_candidate
                    if base_offset is None or abs(candidate - base_offset) > 2.0:
                        # First packet, phone reboot or a different device:
                        # start a fresh window instead of averaging unrelated
                        # clocks.
                        new_offset = candidate
                        reset_clock_window = True
                    else:
                        new_offset = self._prospective_clock_offset_fast(candidate)
            if validated.timestamp > 0.0:
                offset = new_offset if new_offset is not None else 0.0
                desktop_time = validated.timestamp + offset
            else:
                desktop_time = now
            # A phone that rebooted or restored the wrong clock must not inject
            # a pose seconds away from the frame that delivered it.
            if (
                not math.isfinite(desktop_time)
                or desktop_time > now + 0.05
                or now - desktop_time > 0.5
            ):
                self._dropped_samples += 1
                return False

            sample = PhoneSample(
                sequence=validated.sequence,
                timestamp=float(desktop_time),
                quaternion=validated.quaternion,
                gyroscope=validated.gyroscope,
                acceleration=validated.acceleration,
                accuracy=validated.accuracy,
                received_at=now,
                source_address=source,
                screen_rotation=validated.screen_rotation,
            )
            effective_sequence = None if source_changed else self._last_sequence
            if effective_sequence is not None:
                delta = (sample.sequence - effective_sequence) & 0xFFFFFFFF
                if delta == 0:
                    self._dropped_samples += 1
                    return False
                if delta >= 0x80000000:
                    # A small backwards step is likely network reordering and
                    # goes through the reorder buffer; anything older is
                    # stale.  The timestamp check below makes the final call.
                    if (0x100000000 - delta) > 8:
                        self._dropped_samples += 1
                        return False
                    next_sequence = effective_sequence
                else:
                    next_sequence = sample.sequence
            else:
                next_sequence = sample.sequence
            effective_emitted = (
                0.0 if source_changed else self._last_emitted_timestamp
            )
            if sample.timestamp <= effective_emitted + 1e-9:
                self._dropped_samples += 1
                return False

            # Everything validated: commit the source transition, clock
            # candidate, sequence and telemetry together so a rejected packet
            # leaves the previous stream untouched.
            if source_changed:
                # A different phone took over. Do not mix its sequence
                # numbers, clock offset or rate estimate with the previous
                # device. Reset before converting this sample's timestamp.
                self._address = source
                self._last_sequence = None
                self._rate_hz = 0.0
                self._last_received = 0.0
                self._clock_offset = None
                self._clock_candidates.clear()
                self._clock_minima.clear()
                self._clock_next_index = 0
                self._pending.clear()
                self._last_emitted_timestamp = 0.0
                if source:
                    LOGGER.info("phone IMU samples from %s", source)
            if candidate is not None:
                if reset_clock_window:
                    self._reset_clock_window_locked(candidate)
                else:
                    self._append_clock_candidate_locked(candidate)
                    self._clock_offset = new_offset
            self._last_sequence = next_sequence
            self._last_received = sample.received_at
            self._last_accuracy = sample.accuracy
            self._screen_rotation = sample.screen_rotation

            pending = self._pending
            index = len(pending)
            while index and pending[index - 1].timestamp > sample.timestamp:
                index -= 1
            pending.insert(index, sample)
            while len(pending) > self._reorder_samples:
                self._emit_locked(pending.pop(0), emitted)

        self._dispatch(emitted)
        return True

    def _pending_deadline(self) -> Optional[float]:
        with self._lock:
            if not self._pending:
                return None
            return self._pending[0].received_at + self._reorder_deadline_s

    def flush(self, now: Optional[float] = None) -> None:
        """Emit buffered samples whose reorder deadline has passed."""
        stamp = time.monotonic() if now is None else float(now)
        emitted: list[PhoneSample] = []
        with self._lock:
            while self._pending:
                oldest = self._pending[0]
                if stamp - oldest.received_at < self._reorder_deadline_s:
                    break
                self._pending.pop(0)
                self._emit_locked(oldest, emitted)
        if emitted:
            self._dispatch(emitted)

    def _authorized(self, payload) -> bool:
        """Return True when no token is required or the auth tag matches."""
        return bool(self._token_registry.verify_auth_tag(getattr(payload, "auth", b"")))

    def _prospective_clock_offset(self, candidate: float) -> float:
        """Minimum offset after appending ``candidate`` without copying state.

        A bounded deque drops its oldest entry on append.  Mirror that in the
        scan so the prospective minimum matches the resulting window without
        allocating a full copy for every IMU sample.
        """
        candidates = self._clock_candidates
        current_min = self._clock_offset
        if current_min is not None:
            limit = candidates.maxlen
            if not (
                limit is not None
                and len(candidates) >= limit
                and candidates
                and candidates[0] == current_min
            ):
                # The cached minimum stays in the window after appending the
                # candidate, so no full-deque scan is needed on the hot path.
                return min(candidate, current_min)
        limit = candidates.maxlen
        existing: Iterable[float]
        if limit is not None and len(candidates) >= limit and candidates:
            existing = islice(candidates, 1, None)
        else:
            existing = iter(candidates)
        return min(candidate, min(existing, default=candidate))

    def _prospective_clock_offset_fast(self, candidate: float) -> float:
        """O(1) prospective window minimum using the monotonic queue."""
        minima = self._clock_minima
        if not minima:
            return candidate
        # The next append gets index ``_clock_next_index`` and would evict the
        # index ``_clock_next_index - 256`` if it is still the front minimum.
        expired = self._clock_next_index - 256
        if minima[0][1] <= expired:
            base = minima[1][0] if len(minima) > 1 else candidate
        else:
            base = minima[0][0]
        return base if base < candidate else candidate

    def _reset_clock_window_locked(self, candidate: float) -> None:
        self._clock_candidates.clear()
        self._clock_minima.clear()
        self._clock_next_index = 0
        self._append_clock_candidate_locked(candidate)

    def _append_clock_candidate_locked(self, candidate: float) -> None:
        self._clock_candidates.append(candidate)
        index = self._clock_next_index
        self._clock_next_index = index + 1
        minima = self._clock_minima
        while minima and minima[-1][0] > candidate:
            minima.pop()
        minima.append((candidate, index))
        expired = index - 256
        while minima and minima[0][1] <= expired:
            minima.popleft()
        self._clock_offset = minima[0][0]

    def _note_clock_candidate(
        self, candidate: float, source: Optional[str] = None
    ) -> None:
        if not math.isfinite(candidate):
            return
        with self._lock:
            if source is not None and self._address and source != self._address:
                return
            if (
                self._clock_offset is None
                or abs(candidate - self._clock_offset) > 2.0
            ):
                # First packet, phone reboot or a different device: start a
                # fresh window instead of averaging unrelated clocks.
                self._reset_clock_window_locked(candidate)
            else:
                self._append_clock_candidate_locked(candidate)

    def _emit_locked(self, sample: PhoneSample, emitted: list[PhoneSample]) -> None:
        if sample.timestamp <= self._last_emitted_timestamp + 1e-9:
            self._dropped_samples += 1
            return
        previous = self._last_emitted_timestamp
        self._last_emitted_timestamp = sample.timestamp
        if previous > 0.0:
            dt = sample.timestamp - previous
            if 1e-4 < dt < 0.5:
                instant = 1.0 / dt
                self._rate_hz = (
                    instant
                    if self._rate_hz <= 0.0
                    else 0.9 * self._rate_hz + 0.1 * instant
                )
        self._latest = sample
        self._samples += 1
        emitted.append(sample)

    def _dispatch(self, samples: list[PhoneSample]) -> None:
        callback = self.on_sample
        if callback is None:
            return
        for sample in samples:
            try:
                callback(sample)
            except Exception:  # pragma: no cover - callback errors must not kill the receiver
                LOGGER.exception("phone IMU sample callback failed")

    def _validate_imu_payload(
        self, payload: PhoneImuPacket, address
    ) -> Optional[_ValidatedImu]:
        q = payload.quaternion
        g = payload.gyroscope
        a = payload.acceleration
        q_type = type(q)
        g_type = type(g)
        a_type = type(a)
        # ``unpack_imu`` produces tuples of floats on the 240 Hz hot path.
        # Validate them with scalar checks and build the normalized arrays
        # directly; unusual or near-degenerate inputs use the generic path.
        if (
            (q_type is tuple or q_type is list)
            and len(q) == 4
            and (g_type is tuple or g_type is list)
            and len(g) == 3
            and (a_type is tuple or a_type is list)
            and len(a) == 3
        ):
            qx, qy, qz, qw = q
            gx, gy, gz = g
            ax, ay, az = a
            if (
                type(qx) is float
                and type(qy) is float
                and type(qz) is float
                and type(qw) is float
                and type(gx) is float
                and type(gy) is float
                and type(gz) is float
                and type(ax) is float
                and type(ay) is float
                and type(az) is float
                and type(payload.timestamp) is float
            ):
                isfinite = math.isfinite
                if not (
                    isfinite(qx)
                    and isfinite(qy)
                    and isfinite(qz)
                    and isfinite(qw)
                    and isfinite(gx)
                    and isfinite(gy)
                    and isfinite(gz)
                    and isfinite(ax)
                    and isfinite(ay)
                    and isfinite(az)
                    and isfinite(payload.timestamp)
                ):
                    with self._lock:
                        self._parse_errors += 1
                    LOGGER.debug(
                        "ignoring IMU packet with non-finite values from %s",
                        address,
                    )
                    return None
                length = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
                if length >= 1e-7:
                    np_array = np.array
                    if isfinite(length):
                        inv = 1.0 / length
                        # Python floats already default to contiguous float64
                        # arrays; omitting ``dtype`` avoids NumPy's keyword
                        # parsing on every IMU sample.
                        quaternion = np_array(
                            (qx * inv, qy * inv, qz * inv, qw * inv)
                        )
                    else:
                        quaternion = np_array((0.0, 0.0, 0.0, 1.0))
                    return _ValidatedImu(
                        sequence=int(payload.sequence),
                        timestamp=float(payload.timestamp),
                        quaternion=quaternion,
                        gyroscope=np_array(g),
                        acceleration=np_array(a),
                        accuracy=int(payload.accuracy) & 0x03,
                        screen_rotation=int(payload.screen_rotation) & 0x03,
                    )

        quaternion = np.asarray(q, dtype=np.float64)
        gyroscope = np.asarray(g, dtype=np.float64)
        acceleration = np.asarray(a, dtype=np.float64)
        if (
            quaternion.shape != (4,)
            or gyroscope.shape != (3,)
            or acceleration.shape != (3,)
            or not np.all(np.isfinite(quaternion))
            or not np.all(np.isfinite(gyroscope))
            or not np.all(np.isfinite(acceleration))
            or not math.isfinite(payload.timestamp)
        ):
            with self._lock:
                self._parse_errors += 1
            LOGGER.debug("ignoring IMU packet with non-finite values from %s", address)
            return None
        if float(np.linalg.norm(quaternion)) < 1e-8:
            with self._lock:
                self._parse_errors += 1
            return None

        return _ValidatedImu(
            sequence=int(payload.sequence),
            timestamp=float(payload.timestamp),
            quaternion=normalize(quaternion),
            gyroscope=gyroscope,
            acceleration=acceleration,
            accuracy=int(payload.accuracy) & 0x03,
            screen_rotation=int(payload.screen_rotation) & 0x03,
        )

    @staticmethod
    def _source_address(address) -> str:
        try:
            return f"{address[0]}:{address[1]}"
        except (IndexError, TypeError):
            return str(address)

    # ------------------------------------------------------------------
    # State queries
    # ------------------------------------------------------------------
    def latest(self) -> Optional[PhoneSample]:
        with self._lock:
            return self._latest.copy() if self._latest is not None else None

    def stats(self, now: Optional[float] = None) -> PhoneImuStats:
        stamp = time.monotonic() if now is None else float(now)
        with self._lock:
            return PhoneImuStats(
                running=self._running,
                address=self._address,
                last_seen=self._last_received,
                age_s=(stamp - self._last_received) if self._last_received > 0.0 else math.inf,
                rate_hz=self._rate_hz,
                samples=self._samples,
                parse_errors=self._parse_errors,
                auth_failures=self._auth_failures,
                pings=self._pings,
                last_accuracy=self._last_accuracy,
                last_sequence=self._last_sequence or 0,
                screen_rotation=self._screen_rotation,
                accurate=self._last_accuracy >= 2,
                clock_offset_ms=(self._clock_offset or 0.0) * 1000.0,
                dropped_samples=self._dropped_samples,
                buffered_samples=len(self._pending),
                rate_limited=self._limiter.dropped,
            )
