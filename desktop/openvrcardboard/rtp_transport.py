"""Low-latency RTP/UDP transport shared by video, camera and IMU streams.

The transport is deliberately small and standard-library-only.  Every datagram
uses a standard 12-byte RTP fixed header, an application fragment header,
optional XOR parity (``fragment_index == fragment_count``), and a trailing
16-byte pairing-token authenticator.  Unfragmented IMU samples use the same
RTP header with payload type 98 and the 52-byte IMU payload.

Control datagrams (payload type 99) carry NACKs, keyframe requests and receiver
reports used for adaptive FEC, reorder depth and bitrate hints.  Nothing here
depends on WebSocket; the existing WebSocket streams remain the compatibility
fallback when RTP/UDP is unavailable (for example through an ADB USB tunnel,
which only forwards TCP).
"""

from __future__ import annotations

import hmac
import math
import select
import socket
import struct
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, cast

from .protocol import (
    AUTH_SIZE,
    PhoneImuPacket,
    ProtocolError,
    auth_tag,
    pack_imu_payload,
    unpack_imu_payload,
)

RTP_VERSION = 2
RTP_HEADER = struct.Struct("!BBHII")
RTP_HEADER_SIZE = RTP_HEADER.size
FRAGMENT_HEADER = struct.Struct("!IIHH")
FRAGMENT_HEADER_SIZE = FRAGMENT_HEADER.size
NACK_HEADER = struct.Struct("!BBHI")
REPORT_HEADER = struct.Struct("!BBHfffHHI")

RTP_MTU = 1200
RTP_PAYLOAD_VIDEO = 96
RTP_PAYLOAD_CAMERA = 97
RTP_PAYLOAD_IMU = 98
RTP_PAYLOAD_CONTROL = 99

CONTROL_NACK = 1
CONTROL_KEYFRAME_REQUEST = 2
CONTROL_REPORT = 3

IMU_RTP_SSRC = 0x4F565243  # "OVRC"
MAX_FRAME_BYTES = 64 * 1024 * 1024

assert RTP_HEADER_SIZE == 12
assert FRAGMENT_HEADER_SIZE == 12
assert NACK_HEADER.size == 8
assert REPORT_HEADER.size == 24


class RtpError(ValueError):
    """Raised for malformed or unauthenticated RTP datagrams."""


@dataclass(slots=True)
class RtpPacket:
    payload_type: int
    sequence: int
    timestamp: int
    ssrc: int
    payload: bytes
    marker: bool = False
    auth: bytes = b""


@dataclass(slots=True)
class FragmentHeader:
    frame_id: int
    frame_size: int
    fragment_index: int
    fragment_count: int


@dataclass(slots=True)
class RtpControl:
    control_type: int
    frame_id: int = 0
    missing: tuple[int, ...] = ()
    flags: int = 0
    loss_ratio: float = 0.0
    reorder_ratio: float = 0.0
    jitter_ms: float = 0.0
    reorder_depth: int = 1
    fec_percent: int = 0
    target_bitrate_kbps: int = 0


@dataclass(slots=True)
class RtpReport:
    loss_ratio: float = 0.0
    reorder_ratio: float = 0.0
    jitter_ms: float = 0.0
    reorder_depth: int = 1
    fec_percent: int = 0
    target_bitrate_kbps: int = 40000
    flags: int = 0


def pack_rtp(
    payload_type: int,
    sequence: int,
    timestamp: int,
    ssrc: int,
    payload: bytes,
    *,
    marker: bool = False,
    auth: bytes = b"",
) -> bytes:
    """Pack a standard RTP fixed header, payload and optional auth tag."""
    first = (RTP_VERSION << 6) & 0xFF
    second = ((0x80 if marker else 0) | (int(payload_type) & 0x7F)) & 0xFF
    return (
        RTP_HEADER.pack(
            first,
            second,
            int(sequence) & 0xFFFF,
            int(timestamp) & 0xFFFFFFFF,
            int(ssrc) & 0xFFFFFFFF,
        )
        + payload
        + auth
    )


def unpack_rtp(data: bytes, *, auth_length: int = 0) -> RtpPacket:
    if len(data) < RTP_HEADER_SIZE:
        raise RtpError("truncated RTP header")
    first, second, sequence, timestamp, ssrc = RTP_HEADER.unpack_from(data, 0)
    if first >> 6 != RTP_VERSION:
        raise RtpError("unsupported RTP version")
    if first & 0x20:
        raise RtpError("RTP padding is not supported")
    if first & 0x10:
        raise RtpError("RTP header extensions are not supported")
    csrc_count = first & 0x0F
    header_size = RTP_HEADER_SIZE + 4 * csrc_count
    if len(data) < header_size + max(0, int(auth_length)):
        raise RtpError("RTP packet smaller than header and auth tag")
    end = len(data) - max(0, int(auth_length))
    if end < header_size:
        raise RtpError("RTP packet smaller than header and auth tag")
    return RtpPacket(
        payload_type=second & 0x7F,
        sequence=sequence,
        timestamp=timestamp,
        ssrc=ssrc,
        payload=bytes(data[header_size:end]),
        marker=bool(second & 0x80),
        auth=bytes(data[end:]) if auth_length else b"",
    )


def pack_fragment_header(
    frame_id: int,
    frame_size: int,
    fragment_index: int,
    fragment_count: int,
) -> bytes:
    return FRAGMENT_HEADER.pack(
        int(frame_id) & 0xFFFFFFFF,
        int(frame_size) & 0xFFFFFFFF,
        int(fragment_index) & 0xFFFF,
        int(fragment_count) & 0xFFFF,
    )


def unpack_fragment_header(payload: bytes) -> FragmentHeader:
    if len(payload) < FRAGMENT_HEADER_SIZE:
        raise RtpError("truncated fragment header")
    frame_id, frame_size, index, count = FRAGMENT_HEADER.unpack_from(payload, 0)
    if count < 1 or index > count:
        raise RtpError("invalid fragment index")
    if frame_size <= 0 or frame_size > MAX_FRAME_BYTES:
        raise RtpError("invalid frame size")
    return FragmentHeader(frame_id, frame_size, index, count)


def pack_nack_control(frame_id: int, missing: tuple[int, ...] | list[int]) -> bytes:
    if not missing:
        raise ValueError("NACK needs at least one fragment")
    if len(missing) > 0xFFFF:
        raise ValueError("too many fragments in one NACK")
    payload = NACK_HEADER.pack(
        CONTROL_NACK,
        0,
        len(missing),
        int(frame_id) & 0xFFFFFFFF,
    )
    return payload + b"".join(
        struct.pack("!H", int(index) & 0xFFFF) for index in missing
    )


def pack_keyframe_request(frame_id: int = 0) -> bytes:
    return NACK_HEADER.pack(
        CONTROL_KEYFRAME_REQUEST,
        0,
        0,
        int(frame_id) & 0xFFFFFFFF,
    )


def pack_report_control(report: RtpReport) -> bytes:
    return REPORT_HEADER.pack(
        CONTROL_REPORT,
        0,
        int(report.flags) & 0xFFFF,
        min(1.0, max(0.0, float(report.loss_ratio))),
        min(1.0, max(0.0, float(report.reorder_ratio))),
        min(10000.0, max(0.0, float(report.jitter_ms))),
        max(1, min(8, int(report.reorder_depth))),
        max(0, min(100, int(report.fec_percent))),
        max(0, int(report.target_bitrate_kbps)) & 0xFFFFFFFF,
    )


def parse_control(payload: bytes) -> RtpControl:
    if len(payload) < NACK_HEADER.size:
        raise RtpError("truncated RTP control packet")
    kind, _reserved, detail, frame_id = NACK_HEADER.unpack_from(payload, 0)
    if kind == CONTROL_NACK:
        expected = NACK_HEADER.size + 2 * int(detail)
        if detail == 0 or len(payload) != expected:
            raise RtpError("invalid NACK packet")
        missing = tuple(
            struct.unpack_from("!H", payload, NACK_HEADER.size + 2 * index)[0]
            for index in range(int(detail))
        )
        return RtpControl(CONTROL_NACK, frame_id=frame_id, missing=missing)
    if kind == CONTROL_KEYFRAME_REQUEST:
        if len(payload) != NACK_HEADER.size:
            raise RtpError("invalid keyframe request packet")
        return RtpControl(CONTROL_KEYFRAME_REQUEST, frame_id=frame_id)
    if kind == CONTROL_REPORT:
        if len(payload) != REPORT_HEADER.size:
            raise RtpError("invalid receiver report packet")
        (
            _kind,
            _reserved,
            flags,
            loss,
            reorder,
            jitter,
            depth,
            fec_percent,
            bitrate,
        ) = REPORT_HEADER.unpack_from(payload, 0)
        if not (math.isfinite(loss) and math.isfinite(reorder) and math.isfinite(jitter)):
            raise RtpError("non-finite receiver report")
        if not 0.0 <= loss <= 1.0 or not 0.0 <= reorder <= 1.0:
            raise RtpError("receiver report ratio out of range")
        if jitter < 0.0 or not 1 <= depth <= 8:
            raise RtpError("receiver report value out of range")
        return RtpControl(
            CONTROL_REPORT,
            frame_id=frame_id,
            flags=flags,
            loss_ratio=loss,
            reorder_ratio=reorder,
            jitter_ms=jitter,
            reorder_depth=depth,
            fec_percent=fec_percent,
            target_bitrate_kbps=bitrate,
        )
    raise RtpError(f"unknown RTP control type {kind}")


class AdaptiveRtpController:
    """Small receiver-driven adaptation policy shared by reports and tests."""

    def __init__(
        self,
        initial_bitrate_kbps: int = 40000,
        min_bitrate_kbps: int = 1000,
        max_bitrate_kbps: int = 200000,
    ) -> None:
        self.min_bitrate_kbps = max(100, int(min_bitrate_kbps))
        self.max_bitrate_kbps = max(self.min_bitrate_kbps, int(max_bitrate_kbps))
        self.target_bitrate_kbps = min(
            self.max_bitrate_kbps,
            max(self.min_bitrate_kbps, int(initial_bitrate_kbps)),
        )
        self.reorder_depth = 1
        self.fec_percent = 0

    def update(
        self,
        loss_ratio: float,
        reorder_ratio: float,
        jitter_ms: float,
    ) -> RtpReport:
        loss = min(1.0, max(0.0, float(loss_ratio)))
        reorder = min(1.0, max(0.0, float(reorder_ratio)))
        jitter = max(0.0, float(jitter_ms))
        bitrate = self.target_bitrate_kbps
        if loss >= 0.15:
            bitrate = int(bitrate * 0.70)
        elif loss >= 0.05:
            bitrate = int(bitrate * 0.85)
        elif loss >= 0.01:
            bitrate = int(bitrate * 0.95)
        elif loss <= 0.002 and jitter < 10.0:
            bitrate = int(bitrate * 1.05) + 100
        self.target_bitrate_kbps = max(
            self.min_bitrate_kbps, min(self.max_bitrate_kbps, bitrate)
        )
        if reorder >= 0.02 or jitter >= 30.0:
            depth = 4
        elif reorder >= 0.002 or jitter >= 12.0:
            depth = 2
        else:
            depth = 1
        self.reorder_depth = depth
        if loss >= 0.05:
            fec = 25
        elif loss >= 0.01:
            fec = 10
        elif loss >= 0.002 or jitter >= 20.0:
            fec = 5
        else:
            fec = 0
        self.fec_percent = fec
        return RtpReport(
            loss_ratio=loss,
            reorder_ratio=reorder,
            jitter_ms=jitter,
            reorder_depth=depth,
            fec_percent=fec,
            target_bitrate_kbps=self.target_bitrate_kbps,
        )


def _chunk_size(mtu: int, auth_length: int) -> int:
    chunk = int(mtu) - RTP_HEADER_SIZE - FRAGMENT_HEADER_SIZE - int(auth_length)
    if chunk < 64:
        raise ValueError("RTP MTU is too small")
    return chunk


def _xor_chunks(frame: bytes, chunk_size: int, count: int) -> bytes:
    parity = bytearray(chunk_size)
    for index in range(count):
        start = index * chunk_size
        chunk = frame[start : start + chunk_size]
        for offset, value in enumerate(chunk):
            parity[offset] ^= value
    return bytes(parity)


@dataclass(slots=True)
class _CachedFrame:
    frame: bytes
    chunk_size: int
    fragment_count: int
    timestamp: int
    payload_type: int
    frame_id: int


class RtpFragmentSender:
    """Fragments frames into authenticated RTP datagrams with retransmit cache."""

    def __init__(
        self,
        sink: Callable[[bytes], None],
        *,
        payload_type: int,
        token: str = "",
        ssrc: int = 0x4F565243,
        mtu: int = RTP_MTU,
        fec: bool = True,
        cache_frames: int = 64,
        cache_bytes: int = 16 * 1024 * 1024,
        on_report: Optional[Callable[[RtpReport], None]] = None,
        on_keyframe_request: Optional[Callable[[int], None]] = None,
    ) -> None:
        self._sink = sink
        self.payload_type = int(payload_type) & 0x7F
        self._auth = auth_tag(token)
        self.ssrc = int(ssrc) & 0xFFFFFFFF
        self.mtu = int(mtu)
        self.fec = bool(fec)
        self._cache_frames_limit = max(1, int(cache_frames))
        self._cache_bytes_limit = max(1, int(cache_bytes))
        self._on_report = on_report
        self._on_keyframe_request = on_keyframe_request
        self._lock = threading.RLock()
        self._rtp_sequence = 0
        self._control_sequence = 0
        self._cache: OrderedDict[int, _CachedFrame] = OrderedDict()
        self._cache_bytes = 0
        self._last_report: Optional[RtpReport] = None
        self.frames_sent = 0
        self.fragments_sent = 0
        self.retransmits = 0
        self.bytes_sent = 0
        self.reports_received = 0
        self.last_frame_id = 0
        self._controller = AdaptiveRtpController()

    @property
    def auth_length(self) -> int:
        return len(self._auth)

    def _next_sequence_locked(self) -> int:
        sequence = self._rtp_sequence
        self._rtp_sequence = (self._rtp_sequence + 1) & 0xFFFF
        return sequence

    def _fragment_payload(
        self,
        cached: _CachedFrame,
        index: int,
        parity: Optional[bytes],
    ) -> bytes:
        header = pack_fragment_header(
            cached.frame_id,
            len(cached.frame),
            index,
            cached.fragment_count,
        )
        if index == cached.fragment_count:
            data = parity if parity is not None else _xor_chunks(
                cached.frame, cached.chunk_size, cached.fragment_count
            )
        else:
            start = index * cached.chunk_size
            data = cached.frame[start : start + cached.chunk_size]
        return header + data

    def _send_fragment_locked(
        self,
        cached: _CachedFrame,
        index: int,
        parity: Optional[bytes] = None,
    ) -> None:
        sequence = self._next_sequence_locked()
        payload = self._fragment_payload(cached, index, parity)
        marker = index == cached.fragment_count
        packet = pack_rtp(
            cached.payload_type,
            sequence,
            cached.timestamp,
            self.ssrc,
            payload,
            marker=marker,
            auth=self._auth,
        )
        self._sink(packet)
        self.fragments_sent += 1
        self.bytes_sent += len(packet)

    def send_frame(
        self,
        frame: bytes,
        frame_id: int,
        *,
        timestamp: Optional[int] = None,
        fec: Optional[bool] = None,
    ) -> int:
        frame = bytes(frame)
        if not frame:
            return 0
        chunk_size = _chunk_size(self.mtu, len(self._auth))
        count = (len(frame) + chunk_size - 1) // chunk_size
        if count > 0xFFFF:
            raise RtpError("frame needs too many fragments")
        frame_id &= 0xFFFFFFFF
        stamp = frame_id if timestamp is None else int(timestamp) & 0xFFFFFFFF
        cached = _CachedFrame(
            frame=frame,
            chunk_size=chunk_size,
            fragment_count=count,
            timestamp=stamp,
            payload_type=self.payload_type,
            frame_id=frame_id,
        )
        use_fec = self.fec if fec is None else bool(fec)
        parity = _xor_chunks(frame, chunk_size, count) if use_fec else None
        with self._lock:
            self._store_cache_locked(cached)
            self.last_frame_id = frame_id
            for index in range(count):
                self._send_fragment_locked(cached, index, parity)
            if parity is not None:
                self._send_fragment_locked(cached, count, parity)
            self.frames_sent += 1
            return count + (1 if parity is not None else 0)

    def _store_cache_locked(self, cached: _CachedFrame) -> None:
        previous = self._cache.pop(cached.frame_id, None)
        if previous is not None:
            self._cache_bytes -= len(previous.frame)
        self._cache[cached.frame_id] = cached
        self._cache_bytes += len(cached.frame)
        while len(self._cache) > self._cache_frames_limit or (
            self._cache_bytes > self._cache_bytes_limit and len(self._cache) > 1
        ):
            _old_id, old = self._cache.popitem(last=False)
            self._cache_bytes -= len(old.frame)

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()
            self._cache_bytes = 0

    def send_control(self, payload: bytes) -> None:
        with self._lock:
            sequence = self._next_sequence_locked()
        packet = pack_rtp(
            RTP_PAYLOAD_CONTROL,
            sequence,
            0,
            self.ssrc,
            payload,
            auth=self._auth,
        )
        self._sink(packet)

    def handle_control(self, data: bytes) -> Optional[RtpControl]:
        try:
            packet = unpack_rtp(data, auth_length=len(self._auth))
        except RtpError:
            return None
        if self._auth:
            if not hmac.compare_digest(self._auth, packet.auth):
                return None
        elif packet.auth:
            return None
        if packet.payload_type != RTP_PAYLOAD_CONTROL:
            return None
        try:
            control = parse_control(packet.payload)
        except RtpError:
            return None
        report: Optional[RtpReport] = None
        keyframe_callback: Optional[Callable[[int], None]] = None
        with self._lock:
            if control.control_type == CONTROL_NACK:
                cached = self._cache.get(control.frame_id)
                if cached is not None:
                    parity = (
                        _xor_chunks(
                            cached.frame,
                            cached.chunk_size,
                            cached.fragment_count,
                        )
                        if cached.fragment_count in control.missing
                        else None
                    )
                    for index in control.missing:
                        if 0 <= index <= cached.fragment_count:
                            self._send_fragment_locked(cached, index, parity)
                            self.retransmits += 1
            elif control.control_type == CONTROL_KEYFRAME_REQUEST:
                keyframe_callback = self._on_keyframe_request
            elif control.control_type == CONTROL_REPORT:
                self.reports_received += 1
                report = RtpReport(
                    loss_ratio=control.loss_ratio,
                    reorder_ratio=control.reorder_ratio,
                    jitter_ms=control.jitter_ms,
                    reorder_depth=control.reorder_depth,
                    fec_percent=control.fec_percent,
                    target_bitrate_kbps=control.target_bitrate_kbps,
                    flags=control.flags,
                )
                self._last_report = report
                self.fec = control.fec_percent > 0
        if report is not None and self._on_report is not None:
            self._on_report(report)
        if keyframe_callback is not None:
            keyframe_callback(control.frame_id)
        return control

    @property
    def last_report(self) -> Optional[RtpReport]:
        with self._lock:
            return self._last_report


@dataclass(slots=True)
class _Assembly:
    frame_id: int
    frame_size: int
    fragment_count: int
    parts: dict[int, bytes]
    created: float
    last_update: float
    parity: Optional[bytes] = None
    last_nack: float = -math.inf
    nack_attempts: int = 0
    max_index: int = -1


class RtpFragmentReceiver:
    """Reassembles authenticated RTP frames with parity recovery and NACKs."""

    def __init__(
        self,
        *,
        payload_type: int,
        token: str = "",
        mtu: int = RTP_MTU,
        ssrc: int = 0x4F565243,
        control_sender: Optional[Callable[[bytes, object], None]] = None,
        frame_timeout_s: float = 0.15,
        gap_timeout_s: float = 0.08,
        nack_delay_s: float = 0.025,
        nack_interval_s: float = 0.05,
        max_nack_attempts: int = 3,
        max_assemblies: int = 16,
        initial_bitrate_kbps: int = 40000,
        request_keyframe_on_drop: bool = True,
        on_frame_lost: Optional[Callable[[int], None]] = None,
    ) -> None:
        self.payload_type = int(payload_type) & 0x7F
        self._auth = auth_tag(token)
        self.mtu = int(mtu)
        self.ssrc = int(ssrc) & 0xFFFFFFFF
        self._control_sender = control_sender
        self.frame_timeout_s = max(0.02, float(frame_timeout_s))
        self.gap_timeout_s = max(0.01, float(gap_timeout_s))
        self.nack_delay_s = max(0.0, float(nack_delay_s))
        self.nack_interval_s = max(0.005, float(nack_interval_s))
        self.max_nack_attempts = max(0, int(max_nack_attempts))
        self.max_assemblies = max(1, int(max_assemblies))
        self.request_keyframe_on_drop = bool(request_keyframe_on_drop)
        self._on_frame_lost = on_frame_lost
        self._lock = threading.RLock()
        self._assemblies: dict[int, _Assembly] = {}
        self._completed: dict[int, bytes] = {}
        self._next_expected: Optional[int] = None
        self._gap_since: Optional[float] = None
        self._source: object = None
        self._control_sequence = 0
        self._report_sequence = 0
        self._controller = AdaptiveRtpController(
            initial_bitrate_kbps=initial_bitrate_kbps
        )
        self._last_keyframe_request = -math.inf
        self._last_rtp_seq: Optional[int] = None
        self._last_arrival: Optional[float] = None
        self._last_interval: Optional[float] = None
        self._jitter_ms = 0.0

        self.packets_received = 0
        self.bytes_received = 0
        self.fragments_received = 0
        self.duplicate_fragments = 0
        self.reordered_fragments = 0
        self.auth_failures = 0
        self.frames_completed = 0
        self.frames_dropped = 0
        self.fec_recovered = 0
        self.nacks_sent = 0
        self.reports_sent = 0
        self.last_frame_id = 0
        self.last_complete_at = 0.0

        self._window_received = 0
        self._window_lost = 0
        self._window_reordered = 0
        self._window_started = time.monotonic()

    @property
    def auth_length(self) -> int:
        return len(self._auth)

    def _next_control_sequence_locked(self) -> int:
        sequence = self._control_sequence
        self._control_sequence = (self._control_sequence + 1) & 0xFFFF
        return sequence

    def _send_control_locked(self, payload: bytes, source: object) -> None:
        sender = self._control_sender
        if sender is None:
            return
        sequence = self._next_control_sequence_locked()
        packet = pack_rtp(
            RTP_PAYLOAD_CONTROL,
            sequence,
            self._report_sequence,
            self.ssrc,
            payload,
            auth=self._auth,
        )
        try:
            sender(packet, source if source is not None else self._source)
        except Exception:
            pass

    def send_nack(
        self,
        frame_id: int,
        missing: tuple[int, ...] | list[int],
        source: object = None,
    ) -> None:
        if not missing:
            return
        with self._lock:
            payload = pack_nack_control(frame_id, missing)
            self._send_control_locked(payload, source)
            self.nacks_sent += 1

    def _maybe_send_keyframe_request(self, frame_id: int, now: float) -> None:
        if not self.request_keyframe_on_drop:
            return
        if now - self._last_keyframe_request < 1.0:
            return
        self._last_keyframe_request = now
        self._send_control_locked(pack_keyframe_request(frame_id), self._source)

    def _chunk_size_for(self, assembly: _Assembly) -> Optional[int]:
        if assembly.fragment_count <= 1:
            return assembly.frame_size
        for index, data in assembly.parts.items():
            if index < assembly.fragment_count - 1:
                return len(data)
        last = assembly.parts.get(assembly.fragment_count - 1)
        if last is not None and assembly.frame_size > len(last):
            return assembly.frame_size - len(last)
        return None

    def _try_complete_locked(
        self,
        assembly: _Assembly,
        now: float,
    ) -> Optional[bytes]:
        count = assembly.fragment_count
        missing = [index for index in range(count) if index not in assembly.parts]
        if missing:
            if len(missing) != 1 or assembly.parity is None:
                return None
            chunk_size = self._chunk_size_for(assembly)
            if chunk_size is None or chunk_size <= 0:
                return None
            missing_index = missing[0]
            recovered = bytearray(assembly.parity)
            if len(recovered) < chunk_size:
                recovered.extend(b"\x00" * (chunk_size - len(recovered)))
            elif len(recovered) > chunk_size:
                del recovered[chunk_size:]
            for index, data in assembly.parts.items():
                if index >= len(recovered):
                    continue
                for offset, value in enumerate(data):
                    if offset < len(recovered):
                        recovered[offset] ^= value
            if missing_index == count - 1:
                remaining = assembly.frame_size - chunk_size * (count - 1)
                if remaining < 0 or remaining > chunk_size:
                    return None
                recovered = recovered[:remaining]
            assembly.parts[missing_index] = bytes(recovered)
            self.fec_recovered += 1
        try:
            frame = b"".join(
                assembly.parts[index] for index in range(count)
            )
        except KeyError:
            return None
        if len(frame) != assembly.frame_size:
            return None
        del self._assemblies[assembly.frame_id]
        self.frames_completed += 1
        self.last_complete_at = now
        self.last_frame_id = assembly.frame_id
        return frame

    def _advance_past_locked(self, frame_id: int) -> None:
        self._next_expected = (frame_id + 1) & 0xFFFFFFFF
        self._gap_since = None

    def _drain_completed_locked(self, out: list[bytes], now: float) -> None:
        next_id = self._next_expected
        if next_id is None:
            if not self._completed:
                return
            frame_id = min(self._completed, key=lambda value: int(value))
            frame = self._completed.pop(frame_id)
            out.append(frame)
            next_id = (frame_id + 1) & 0xFFFFFFFF
            self._next_expected = next_id
            self._gap_since = now
        assert next_id is not None
        while True:
            next_frame = self._completed.get(next_id)
            if next_frame is None:
                break
            del self._completed[next_id]
            out.append(next_frame)
            next_id = (next_id + 1) & 0xFFFFFFFF
            self._next_expected = next_id
            self._gap_since = None
        if self._completed and self._gap_since is None:
            self._gap_since = now

    def _store_completed_locked(
        self,
        frame_id: int,
        frame: bytes,
        now: float,
        out: list[bytes],
    ) -> None:
        if self._next_expected is None:
            self._next_expected = frame_id
        expected = self._next_expected
        if frame_id == expected:
            out.append(frame)
            self._next_expected = (frame_id + 1) & 0xFFFFFFFF
            self._gap_since = None
            self._drain_completed_locked(out, now)
            return
        # Treat 32-bit unsigned wrap correctly for frame ids near the wrap.
        distance = (frame_id - expected) & 0xFFFFFFFF
        if distance < 0x80000000:
            if distance > 64:
                self.frames_dropped += 1
                return
            self._completed[frame_id] = frame
            if self._gap_since is None:
                self._gap_since = now
        else:
            self.frames_dropped += 1

    def _drop_assembly_locked(
        self,
        assembly: _Assembly,
        now: float,
        out: list[bytes],
    ) -> None:
        self._assemblies.pop(assembly.frame_id, None)
        if assembly.frame_id in self._completed:
            return
        missing = assembly.fragment_count - len(assembly.parts)
        if missing > 0:
            self.frames_dropped += 1
            self._window_lost += max(1, missing)
            self._maybe_send_keyframe_request(assembly.frame_id, now)
            if self._on_frame_lost is not None:
                callback = self._on_frame_lost
                try:
                    callback(assembly.frame_id)
                except Exception:
                    pass
        if (
            self._next_expected is not None
            and assembly.frame_id == self._next_expected
        ):
            # Skip the lost frame and deliver the next completed frame if any.
            next_ids = [
                fid
                for fid in self._completed
                if ((fid - assembly.frame_id) & 0xFFFFFFFF) < 0x80000000
            ]
            if next_ids:
                next_id = min(
                    next_ids,
                    key=lambda value: (value - assembly.frame_id) & 0xFFFFFFFF,
                )
                self._next_expected = next_id
                self._drain_completed_locked(out, now)
            else:
                self._advance_past_locked(assembly.frame_id)

    def add_datagram(
        self,
        data: bytes,
        now: Optional[float] = None,
        source: object = None,
    ) -> list[bytes]:
        stamp = time.monotonic() if now is None else float(now)
        try:
            packet = unpack_rtp(data, auth_length=len(self._auth))
        except RtpError:
            return []
        if self._auth:
            if not hmac.compare_digest(self._auth, packet.auth):
                with self._lock:
                    self.auth_failures += 1
                return []
        elif packet.auth:
            with self._lock:
                self.auth_failures += 1
            return []
        if packet.payload_type != self.payload_type:
            return []
        out: list[bytes] = []
        with self._lock:
            self.packets_received += 1
            self.bytes_received += len(data)
            if source is not None:
                self._source = source
            self._update_jitter_locked(packet.sequence, stamp)
            try:
                header = unpack_fragment_header(packet.payload)
            except RtpError:
                return []
            fragment_data = packet.payload[FRAGMENT_HEADER_SIZE:]
            assembly = self._assemblies.get(header.frame_id)
            if assembly is None:
                if (
                    self._next_expected is not None
                    and ((header.frame_id - self._next_expected) & 0xFFFFFFFF)
                    >= 0x80000000
                ):
                    return []
                if len(self._assemblies) >= self.max_assemblies:
                    oldest = min(
                        self._assemblies.values(),
                        key=lambda item: item.created,
                    )
                    self._drop_assembly_locked(oldest, stamp, out)
                assembly = _Assembly(
                    frame_id=header.frame_id,
                    frame_size=header.frame_size,
                    fragment_count=header.fragment_count,
                    parts={},
                    created=stamp,
                    last_update=stamp,
                )
                self._assemblies[header.frame_id] = assembly
            elif (
                assembly.frame_size != header.frame_size
                or assembly.fragment_count != header.fragment_count
            ):
                return out
            if header.fragment_index == header.fragment_count:
                if assembly.parity is not None:
                    self.duplicate_fragments += 1
                    self._window_received += 1
                    return out
                assembly.parity = fragment_data
                self.fragments_received += 1
                self._window_received += 1
            else:
                if header.fragment_index in assembly.parts:
                    self.duplicate_fragments += 1
                    self._window_received += 1
                    return out
                if header.fragment_index < assembly.max_index:
                    self.reordered_fragments += 1
                    self._window_reordered += 1
                else:
                    assembly.max_index = header.fragment_index
                assembly.parts[header.fragment_index] = fragment_data
                self.fragments_received += 1
                self._window_received += 1
            assembly.last_update = stamp
            frame = self._try_complete_locked(assembly, stamp)
            if frame is not None:
                self._store_completed_locked(header.frame_id, frame, stamp, out)
            else:
                self._maybe_nack_locked(assembly, stamp)
            self._drain_completed_locked(out, stamp)
        return out

    def _maybe_nack_locked(self, assembly: _Assembly, now: float) -> None:
        if self.max_nack_attempts <= 0:
            return
        if now - assembly.last_update < self.nack_delay_s:
            return
        if assembly.nack_attempts >= self.max_nack_attempts:
            return
        if now - assembly.last_nack < self.nack_interval_s:
            return
        missing = [
            index
            for index in range(assembly.fragment_count)
            if index not in assembly.parts
        ]
        if not missing:
            return
        assembly.last_nack = now
        assembly.nack_attempts += 1
        payload = pack_nack_control(assembly.frame_id, missing)
        self._send_control_locked(payload, self._source)
        self.nacks_sent += 1

    def _update_jitter_locked(self, sequence: int, now: float) -> None:
        if self._last_arrival is not None:
            interval = max(0.0, now - self._last_arrival)
            if self._last_interval is not None:
                delta = abs(interval - self._last_interval) * 1000.0
                self._jitter_ms = (
                    0.9 * self._jitter_ms + 0.1 * delta
                    if self._jitter_ms > 0.0
                    else delta
                )
            self._last_interval = interval
        self._last_arrival = now
        if self._last_rtp_seq is not None:
            delta = (int(sequence) - self._last_rtp_seq) & 0xFFFF
            if delta == 0 or delta >= 0x8000:
                self.reordered_fragments += 1
                self._window_reordered += 1
        self._last_rtp_seq = int(sequence)

    def poll(
        self,
        now: Optional[float] = None,
        source: object = None,
    ) -> list[bytes]:
        stamp = time.monotonic() if now is None else float(now)
        out: list[bytes] = []
        with self._lock:
            if source is not None:
                self._source = source
            for assembly in list(self._assemblies.values()):
                if stamp - assembly.created >= self.frame_timeout_s:
                    self._drop_assembly_locked(assembly, stamp, out)
                else:
                    self._maybe_nack_locked(assembly, stamp)
            if (
                self._gap_since is not None
                and self._completed
                and stamp - self._gap_since >= self.gap_timeout_s
            ):
                next_ids = [
                    fid
                    for fid in self._completed
                    if self._next_expected is None
                    or ((fid - self._next_expected) & 0xFFFFFFFF) < 0x80000000
                ]
                if next_ids:
                    self._next_expected = min(
                        next_ids,
                        key=lambda value: (
                            (value - (self._next_expected or 0)) & 0xFFFFFFFF
                        ),
                    )
                    self._gap_since = None
                    self._drain_completed_locked(out, stamp)
            self._drain_completed_locked(out, stamp)
        return out

    def build_report(
        self,
        now: Optional[float] = None,
        *,
        reset_window: bool = False,
    ) -> RtpReport:
        stamp = time.monotonic() if now is None else float(now)
        with self._lock:
            received = self._window_received
            lost = self._window_lost
            reordered = self._window_reordered
            total = received + lost
            loss_ratio = (lost / total) if total > 0 else 0.0
            reorder_ratio = (reordered / received) if received > 0 else 0.0
            report = self._controller.update(
                loss_ratio,
                reorder_ratio,
                self._jitter_ms,
            )
            if reset_window:
                self._window_received = 0
                self._window_lost = 0
                self._window_reordered = 0
                self._window_started = stamp
        return report

    def build_report_datagram(
        self,
        now: Optional[float] = None,
        *,
        reset_window: bool = True,
    ) -> bytes:
        report = self.build_report(now, reset_window=reset_window)
        with self._lock:
            self._report_sequence = (self._report_sequence + 1) & 0xFFFFFFFF
            sequence = self._next_control_sequence_locked()
            self.reports_sent += 1
            return pack_rtp(
                RTP_PAYLOAD_CONTROL,
                sequence,
                self._report_sequence,
                self.ssrc,
                pack_report_control(report),
                auth=self._auth,
            )

    def stats(self) -> dict[str, object]:
        with self._lock:
            return {
                "packets_received": self.packets_received,
                "bytes_received": self.bytes_received,
                "fragments_received": self.fragments_received,
                "duplicate_fragments": self.duplicate_fragments,
                "reordered_fragments": self.reordered_fragments,
                "auth_failures": self.auth_failures,
                "frames_completed": self.frames_completed,
                "frames_dropped": self.frames_dropped,
                "fec_recovered": self.fec_recovered,
                "nacks_sent": self.nacks_sent,
                "jitter_ms": self._jitter_ms,
                "pending_frames": len(self._assemblies),
                "completed_frames": len(self._completed),
            }


class RtpUdpSender:
    """UDP socket endpoint around :class:`RtpFragmentSender` with control RX."""

    def __init__(
        self,
        destination: tuple[str, int],
        *,
        payload_type: int,
        token: str = "",
        mtu: int = RTP_MTU,
        fec: bool = True,
        bind_host: str = "0.0.0.0",
        on_report: Optional[Callable[[RtpReport], None]] = None,
        on_keyframe_request: Optional[Callable[[int], None]] = None,
        socket_factory: Callable[..., socket.socket] = socket.socket,
    ) -> None:
        self.destination = (str(destination[0]), int(destination[1]))
        self._socket = socket_factory(socket.AF_INET, socket.SOCK_DGRAM)
        self._socket.bind((bind_host, 0))
        try:
            self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 * 1024 * 1024)
        except OSError:
            pass
        self._send_lock = threading.Lock()
        self.sender = RtpFragmentSender(
            self._send,
            payload_type=payload_type,
            token=token,
            mtu=mtu,
            fec=fec,
            on_report=on_report,
            on_keyframe_request=on_keyframe_request,
        )
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._started_at = 0.0
        self._first_frame_at = 0.0
        self._last_control_at = 0.0

    @property
    def local_port(self) -> int:
        try:
            return int(self._socket.getsockname()[1])
        except OSError:
            return 0

    @property
    def last_control_at(self) -> float:
        return self._last_control_at

    def _send(self, data: bytes) -> None:
        with self._send_lock:
            self._socket.sendto(data, self.destination)

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._started_at = time.monotonic()
        self._first_frame_at = 0.0
        self._last_control_at = 0.0
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._receive_loop,
            name="openvrcardboard-rtp-control",
            daemon=True,
        )
        self._thread.start()

    def send_frame(
        self,
        frame: bytes,
        frame_id: int,
        *,
        timestamp: Optional[int] = None,
    ) -> int:
        result = self.sender.send_frame(frame, frame_id, timestamp=timestamp)
        if result and self._first_frame_at == 0.0:
            self._first_frame_at = time.monotonic()
        return result

    def is_healthy(
        self,
        *,
        now: Optional[float] = None,
        timeout_s: float = 2.0,
    ) -> bool:
        """Return False when frames flow but the receiver reports nothing."""
        if self.sender.frames_sent == 0:
            return True
        current = time.monotonic() if now is None else float(now)
        last = self._last_control_at
        if last > 0.0:
            return current - last <= max(0.0, float(timeout_s))
        first = self._first_frame_at or self._started_at
        return current - first <= max(0.0, float(timeout_s))

    def _receive_loop(self) -> None:
        source_host = self.destination[0]
        while not self._stop.is_set():
            try:
                readable, _, _ = select.select([self._socket], [], [], 0.05)
            except (OSError, ValueError):
                break
            if not readable:
                continue
            for _ in range(16):
                try:
                    ready, _, _ = select.select([self._socket], [], [], 0)
                except (OSError, ValueError):
                    return
                if not ready:
                    break
                try:
                    data, address = self._socket.recvfrom(4096)
                except (BlockingIOError, InterruptedError):
                    break
                except OSError:
                    return
                if address and source_host and address[0] != source_host:
                    continue
                control = self.sender.handle_control(data)
                if control is not None:
                    self._last_control_at = time.monotonic()

    def close(self) -> None:
        self._stop.set()
        with self._send_lock:
            try:
                self._socket.close()
            except OSError:
                pass
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)
        self._thread = None
        self._running = False

    def stats(self) -> dict[str, object]:
        return {
            "frames_sent": self.sender.frames_sent,
            "fragments_sent": self.sender.fragments_sent,
            "retransmits": self.sender.retransmits,
            "bytes_sent": self.sender.bytes_sent,
            "reports_received": self.sender.reports_received,
            "local_port": self.local_port,
        }


class RtpUdpReceiver:
    """UDP socket endpoint around :class:`RtpFragmentReceiver`."""

    def __init__(
        self,
        bind_host: str,
        bind_port: int,
        *,
        payload_type: int,
        token: str = "",
        mtu: int = RTP_MTU,
        on_frame: Callable[[bytes], None],
        allowed_host: str = "",
        frame_timeout_s: float = 0.15,
        initial_bitrate_kbps: int = 40000,
        report_interval_s: float = 0.5,
        request_keyframe_on_drop: bool = True,
        on_frame_lost: Optional[Callable[[int], None]] = None,
        socket_factory: Callable[..., socket.socket] = socket.socket,
    ) -> None:
        self._socket = socket_factory(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self._socket.bind((bind_host, int(bind_port)))
            try:
                self._socket.setsockopt(
                    socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024
                )
            except OSError:
                pass
        except Exception:
            try:
                self._socket.close()
            except OSError:
                pass
            raise
        self._allowed_host = str(allowed_host or "")
        self._on_frame = on_frame
        self._report_interval_s = max(0.05, float(report_interval_s))
        self._last_report_at = 0.0
        self._last_source: Optional[tuple] = None
        self._send_lock = threading.Lock()
        self.receiver = RtpFragmentReceiver(
            payload_type=payload_type,
            token=token,
            mtu=mtu,
            control_sender=self._send_control,
            frame_timeout_s=frame_timeout_s,
            initial_bitrate_kbps=initial_bitrate_kbps,
            request_keyframe_on_drop=request_keyframe_on_drop,
            on_frame_lost=on_frame_lost,
        )
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._running = False

    @property
    def local_port(self) -> int:
        try:
            return int(self._socket.getsockname()[1])
        except OSError:
            return 0

    def _send_control(self, data: bytes, source: object) -> None:
        if not source:
            return
        try:
            with self._send_lock:
                self._socket.sendto(data, cast(tuple[str, int], source))
        except OSError:
            pass

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._receive_loop,
            name="openvrcardboard-rtp-receive",
            daemon=True,
        )
        self._thread.start()

    def _deliver(self, frames: list[bytes]) -> None:
        for frame in frames:
            try:
                self._on_frame(frame)
            except Exception:
                pass

    def _receive_loop(self) -> None:
        while not self._stop.is_set():
            try:
                readable, _, _ = select.select([self._socket], [], [], 0.02)
            except (OSError, ValueError):
                break
            now = time.monotonic()
            if readable:
                for _ in range(32):
                    try:
                        ready, _, _ = select.select([self._socket], [], [], 0)
                    except (OSError, ValueError):
                        return
                    if not ready:
                        break
                    try:
                        data, address = self._socket.recvfrom(4096)
                    except (BlockingIOError, InterruptedError):
                        break
                    except OSError:
                        return
                    if self._allowed_host and address[0] != self._allowed_host:
                        continue
                    self._last_source = address
                    frames = self.receiver.add_datagram(data, now, address)
                    self._deliver(frames)
            frames = self.receiver.poll(now, self._last_source)
            self._deliver(frames)
            if (
                self._last_source is not None
                and now - self._last_report_at >= self._report_interval_s
            ):
                self._last_report_at = now
                datagram = self.receiver.build_report_datagram(now)
                self._send_control(datagram, self._last_source)

    def close(self) -> None:
        self._stop.set()
        try:
            self._socket.close()
        except OSError:
            pass
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)
        self._thread = None
        self._running = False

    def stats(self) -> dict[str, object]:
        return self.receiver.stats()


# ---------------------------------------------------------------------------
# RTP IMU (payload type 98, 52-byte IMU payload)
# ---------------------------------------------------------------------------
def pack_rtp_imu(
    sequence: int,
    timestamp: float,
    quaternion: Sequence[float],
    gyroscope: Sequence[float],
    acceleration: Sequence[float],
    accuracy: int,
    screen_rotation: int = 0,
    *,
    token: str = "",
    ssrc: int = IMU_RTP_SSRC,
    rtp_timestamp: Optional[int] = None,
    marker: bool = False,
) -> bytes:
    payload = pack_imu_payload(
        timestamp,
        quaternion,
        gyroscope,
        acceleration,
        accuracy,
        screen_rotation,
    )
    return pack_rtp(
        RTP_PAYLOAD_IMU,
        int(sequence) & 0xFFFF,
        int(sequence if rtp_timestamp is None else rtp_timestamp) & 0xFFFFFFFF,
        ssrc,
        payload,
        marker=marker,
        auth=auth_tag(token),
    )


def is_rtp_imu(data: bytes) -> bool:
    return (
        len(data) >= RTP_HEADER_SIZE
        and (data[0] >> 6) == RTP_VERSION
        and (data[1] & 0x7F) == RTP_PAYLOAD_IMU
    )


def parse_rtp_imu(data: bytes) -> tuple[int, bytes, bytes]:
    """Return ``(rtp_sequence, imu_payload, auth)`` for an RTP IMU packet."""
    if not is_rtp_imu(data):
        raise ProtocolError("not an RTP IMU packet")
    packet = unpack_rtp(data, auth_length=0)
    if packet.payload_type != RTP_PAYLOAD_IMU:
        raise ProtocolError("not an RTP IMU packet")
    if len(packet.payload) == 52:
        return packet.sequence, packet.payload, b""
    if len(packet.payload) == 52 + AUTH_SIZE:
        return (
            packet.sequence,
            packet.payload[:52],
            packet.payload[52 : 52 + AUTH_SIZE],
        )
    raise ProtocolError("invalid RTP IMU payload size")


def unpack_rtp_imu(
    data: bytes,
    sequence: int,
) -> PhoneImuPacket:
    _raw_sequence, payload, auth = parse_rtp_imu(data)
    return unpack_imu_payload(payload, sequence, auth)
