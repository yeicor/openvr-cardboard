"""WebSocket server that streams encoded phone video frames.

The capture and encoding sources live in :mod:`openvrcardboard.video`; this
module owns the client protocol, per-client queues and the capture thread.
"""

from __future__ import annotations

import base64
import json
import logging
import secrets
import socket
import struct
import threading
import time
from dataclasses import asdict, dataclass, field
from queue import Empty, Full, Queue
from typing import Any, Optional, cast
from urllib.parse import parse_qs, urlparse

from .config import PhoneConfig
from .encoder import create_stream_encoder, parameter_sets
from .pairing import TokenRegistry
from .protocol import pack_video_frame
from .rtp_transport import RTP_MTU, RTP_PAYLOAD_VIDEO, RtpUdpSender
from .video import (
    VideoError,
    VideoSource,
    VideoStreamStats,
    create_source,
    frame_dimensions,
    layout_value,
)

LOGGER = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# WebSocket server
# ---------------------------------------------------------------------------
@dataclass
class _Client:
    connection: Any
    queue: Queue[Any]
    send_lock: threading.Lock
    address: str = ""
    info: Optional[dict] = None
    active: bool = True
    control: Queue[Any] = field(
        default_factory=lambda: Queue(maxsize=32)
    )
    wake: threading.Event = field(default_factory=threading.Event)
    token: str = ""
    rtp_sender: Optional[Any] = None
    rtp_lock: threading.Lock = field(default_factory=threading.Lock)
    rtp_report: Optional[Any] = None
    rtp_keyframe_requests: int = 0


class _I420StreamPipeline:
    """Bounded latest-frame render -> ffmpeg-feed pipeline.

    Rendering and feeding ffmpeg run on separate threads so a blocking stdin
    write never stops the capture loop from reading the next eye frame.  The
    packet queue owned by :class:`FfmpegVideoEncoder` is drained continuously
    and delivered to the server on the capture pipeline's behalf.
    """

    def __init__(self, encoder: Any, on_packet) -> None:
        self.encoder = encoder
        self._on_packet = on_packet
        self._queue: Queue[Any] = Queue(maxsize=2)
        self._stop = threading.Event()
        self._error = ""
        self._error_lock = threading.Lock()
        self._writer = threading.Thread(
            target=self._writer_loop,
            name="openvrcardboard-encoder-writer",
            daemon=True,
        )
        self._drainer = threading.Thread(
            target=self._drainer_loop,
            name="openvrcardboard-encoder-packets",
            daemon=True,
        )

    @property
    def error(self) -> str:
        with self._error_lock:
            return self._error

    def _set_error(self, exc: BaseException) -> None:
        with self._error_lock:
            if not self._error:
                self._error = str(exc) or exc.__class__.__name__
        self._stop.set()

    def start(self) -> None:
        try:
            self._writer.start()
            self._drainer.start()
        except BaseException:
            self.stop()
            raise

    def submit(self, payload: Any) -> None:
        if self._stop.is_set():
            return
        try:
            self._queue.put_nowait(payload)
        except Full:
            # Keep latency bounded to the newest frame if ffmpeg stalls.
            try:
                self._queue.get_nowait()
            except Empty:
                pass
            try:
                self._queue.put_nowait(payload)
            except Full:
                pass

    def _writer_loop(self) -> None:
        try:
            while not self._stop.is_set():
                try:
                    payload = self._queue.get(timeout=0.02)
                except Empty:
                    continue
                if self._stop.is_set():
                    break
                try:
                    self.encoder.submit_payload(payload)
                except Exception as exc:
                    self._set_error(exc)
                    break
        except Exception as exc:  # pragma: no cover - thread guard
            self._set_error(exc)

    def _drainer_loop(self) -> None:
        collect = getattr(self.encoder, "collect_packets", None)
        if not callable(collect):
            return
        try:
            while not self._stop.is_set():
                try:
                    packets = collect(timeout=0.05)
                except Exception as exc:
                    self._set_error(exc)
                    break
                for packet in packets:
                    try:
                        self._on_packet(packet)
                    except Exception as exc:  # pragma: no cover - publish guard
                        LOGGER.warning("failed to publish encoded packet: %s", exc)
        except Exception as exc:  # pragma: no cover - thread guard
            self._set_error(exc)

    def stop(self, timeout: float = 0.5) -> None:
        self._stop.set()
        current = threading.current_thread()
        for thread in (self._writer, self._drainer):
            if thread is not current and thread.is_alive():
                thread.join(timeout=timeout)


class VideoStreamServer:
    """Capture/encode thread plus a WebSocket server for the phone app."""

    _CLIENT_IO_TIMEOUT = 2.0
    _RTP_FEEDBACK_TIMEOUT_S = 2.5

    def __init__(
        self,
        config: PhoneConfig,
        host: str = "0.0.0.0",
        view_provider=None,
        capture_provider=None,
        token_registry=None,
    ):
        self.config = config
        self.host = host
        self.view_provider = view_provider
        self.capture_provider = capture_provider
        self.token_registry = token_registry or TokenRegistry()
        self.width = max(16, int(config.width))
        self.height = max(16, int(config.height))
        self.layout = config.layout if config.layout in ("mono", "sbs", "top_bottom") else "sbs"
        self.frame_width, self.frame_height = frame_dimensions(
            self.layout, self.width, self.height
        )

        self._running = False
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._video_ready = threading.Event()
        self._start_error = ""
        self._capture_thread: Optional[threading.Thread] = None
        self._server_thread: Optional[threading.Thread] = None
        self._server: Any = None
        self._source: Optional[VideoSource] = None

        self._clients: list[_Client] = []
        self._clients_lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._control_lock = threading.RLock()
        # Guards the negotiated format tuple read when a phone connects and
        # updated by the capture thread on first keyframe/fallback.
        self._format_lock = threading.Lock()
        self._sequence = 0
        self._frames = 0
        self._fps = 0.0
        self._jpeg_bytes = 0
        self._last_error = ""
        self._local_port = int(config.video_port)
        self._session = secrets.token_hex(2)
        self._raw_frames = 0
        self._composed_frames = 0
        self._prepare_ms = 0.0
        self._encoder = None
        self._codec = "jpeg"
        self._encoded_bytes = 0
        self._keyframes = 0
        self._encoder_error = ""
        self._csd = b""
        self._last_keyframe: Optional[bytes] = None
        self._last_encode_time = 0.0
        self._fallback_requested = False
        self._announced_codec = "jpeg"
        self._announced_csd = b""

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    @property
    def running(self) -> bool:
        return self._running

    @property
    def local_port(self) -> int:
        return self._local_port

    def start(self, timeout: float = 5.0) -> None:
        with self._control_lock:
            self._start_locked(timeout)

    def _start_locked(self, timeout: float) -> None:
        if self._running:
            return
        for old in (self._server_thread, self._capture_thread):
            if old is not None and old.is_alive():
                LOGGER.warning(
                    "video server is still stopping; not starting another listener"
                )
                return
        self._server_thread = None
        self._capture_thread = None
        self._stop.clear()
        self._ready.clear()
        self._video_ready.clear()
        self._start_error = ""
        self._last_error = ""
        self._fallback_requested = False
        self._running = True

        self._server_thread = threading.Thread(
            target=self._server_loop, name="openvrcardboard-video-server", daemon=True
        )
        self._capture_thread = threading.Thread(
            target=self._capture_loop, name="openvrcardboard-video-capture", daemon=True
        )
        try:
            self._server_thread.start()
            self._capture_thread.start()
        except BaseException:
            self.stop()
            raise

        if not self._ready.wait(timeout):
            self.stop()
            raise VideoError("video server did not start in time")
        if self._start_error:
            error = self._start_error
            self.stop()
            raise VideoError(error)
        LOGGER.info(
            "video streaming %s %dx%d (per eye %dx%d) on port %d",
            self.layout,
            self.frame_width,
            self.frame_height,
            self.width,
            self.height,
            self._local_port,
        )

    def stop(self) -> None:
        with self._control_lock:
            self._stop_locked()

    def _stop_locked(self) -> None:
        with self._lifecycle_lock:
            if (
                not self._running
                and self._server is None
                and self._server_thread is None
                and self._capture_thread is None
            ):
                return
            self._running = False
            self._stop.set()
            server = self._server

        with self._clients_lock:
            clients = list(self._clients)
        for client in clients:
            client.active = False
            client.wake.set()
            self._disable_client_rtp(client)
            self._abort_connection(client.connection)

        if server is not None:
            try:
                server.shutdown()
            except Exception:
                pass
        for name in ("_server_thread", "_capture_thread"):
            thread = getattr(self, name)
            if thread is not None:
                try:
                    thread.join(timeout=2.0)
                except RuntimeError:
                    pass
                if not thread.is_alive() and getattr(self, name) is thread:
                    setattr(self, name, None)
        with self._lifecycle_lock:
            if self._server is server:
                self._server = None
        if self._source is not None:
            try:
                self._source.close()
            except Exception:
                pass
            self._source = None
        if self._encoder is not None:
            try:
                self._encoder.close()
            except Exception:
                pass
            self._encoder = None
        with self._format_lock:
            self._codec = "jpeg"
            self._csd = b""
            self._last_keyframe = None
            self._announced_codec = "jpeg"
            self._announced_csd = b""
        with self._clients_lock:
            self._clients.clear()
        LOGGER.info("video stream stopped")

    def __enter__(self) -> "VideoStreamServer":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    # ------------------------------------------------------------------
    # Server thread
    # ------------------------------------------------------------------
    def _server_loop(self) -> None:
        try:
            from websockets.sync.server import serve
        except ImportError:
            self._start_error = "video streaming needs the 'websockets' package"
            self._ready.set()
            return
        listener = None
        try:
            listener = socket.create_server(
                (self.host, int(self.config.video_port)), backlog=16
            )
            self._local_port = int(listener.getsockname()[1])
            server = serve(
                self._handle_client,
                sock=listener,
                max_size=1 << 20,
                compression=None,
                open_timeout=2.0,
                ping_interval=20.0,
                ping_timeout=20.0,
                close_timeout=1.0,
            )
            with self._lifecycle_lock:
                stopped_before_start = self._stop.is_set() or not self._running
                if not stopped_before_start:
                    self._server = server
                    self._ready.set()
            if stopped_before_start:
                self._discard_unstarted_server(server)
                return
            try:
                server.serve_forever()
            finally:
                try:
                    server.shutdown()
                except Exception:
                    pass
                with self._lifecycle_lock:
                    if self._server is server:
                        self._server = None
        except Exception as exc:
            self._start_error = f"could not start video server on port {self.config.video_port}: {exc}"
            self._ready.set()
            LOGGER.warning(self._start_error)
        finally:
            if listener is not None:
                try:
                    listener.close()
                except OSError:
                    pass
            if not self._running:
                self._ready.set()

    @staticmethod
    def _discard_unstarted_server(server) -> None:
        """Release a websockets server whose serve_forever() never ran."""
        sock = getattr(server, "socket", None)
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass
        for name in ("shutdown_notifier", "shutdown_watcher"):
            sock = getattr(server, name, None)
            if sock is not None:
                try:
                    sock.close()
                except Exception:
                    pass

    def _handle_client(self, connection) -> None:
        raw_socket = getattr(connection, "socket", None)
        set_timeout = getattr(raw_socket, "settimeout", None)
        if callable(set_timeout):
            try:
                set_timeout(self._CLIENT_IO_TIMEOUT)
            except Exception:
                pass
        path = ""
        try:
            path = connection.request.path
        except Exception:
            pass
        parsed = urlparse(path)
        if parsed.path != "/video":
            self._control_send(connection, {"type": "error", "message": "unknown path"})
            connection.close()
            return
        query = parse_qs(parsed.query)
        supplied = (query.get("token") or [""])[0]
        if self._tokens_required() and not self._token_authorized(supplied):
            self._control_send(connection, {"type": "error", "message": "invalid pairing token"})
            connection.close()
            return

        client = _Client(
            connection=connection,
            queue=Queue(maxsize=1),
            send_lock=threading.Lock(),
            address=str(getattr(connection, "remote_address", "")),
            info={},
            token=str(supplied or ""),
        )
        LOGGER.info("phone video client connected: %s", client.address)
        sender = None
        try:
            # Wait briefly for the capture thread to decide between JPEG and a
            # hardware codec, otherwise the phone would configure the wrong
            # decoder and then see a different payload format.
            if not self._video_ready.is_set():
                self._video_ready.wait(timeout=2.0)

            # Register and send the welcome under the client's send lock.
            # Control broadcasts snapshot the client list without holding the
            # send lock, then block on send_lock; this both guarantees welcome
            # is the first message on the wire and prevents a recenter/control
            # broadcast from slipping through between welcome and registration.
            with client.send_lock:
                with self._clients_lock:
                    if not self._running:
                        raise ConnectionError("video server is stopping")
                    self._clients.append(client)
                with self._format_lock:
                    codec = self._codec
                    csd = self._csd
                    last_keyframe = self._last_keyframe
                connection.send(
                    json.dumps(
                        {
                            "type": "welcome",
                            "protocol": 2,
                            "session": self._session,
                            "video_transport": "rtp_udp",
                            "imu_transport": "rtp_udp",
                            "rtp_mtu": RTP_MTU,
                            "video": {
                                "codec": codec,
                                "layout": self.layout,
                                "width": self.frame_width,
                                "height": self.frame_height,
                                "per_eye_width": self.width,
                                "per_eye_height": self.height,
                                "fps": int(self.config.fps),
                                "quality": int(self.config.jpeg_quality),
                                "bitrate_mbps": float(self.config.bitrate_mbps),
                                "csd": base64.b64encode(csd).decode("ascii")
                                if csd
                                else "",
                                "lens": asdict(self.config.lens),
                            },
                        },
                        separators=(",", ":"),
                    )
                )
            if last_keyframe is not None:
                try:
                    if client.queue.empty():
                        client.queue.put_nowait(last_keyframe)
                except Full:
                    pass
            sender_thread = threading.Thread(
                target=self._client_sender,
                args=(client,),
                name="openvrcardboard-video-client",
                daemon=True,
            )
            sender_thread.start()
            sender = sender_thread
            while self._running and client.active:
                try:
                    message = connection.recv(timeout=0.5)
                except TimeoutError:
                    continue
                except Exception:
                    break
                if message is None:
                    break
                if isinstance(message, bytes):
                    continue
                self._handle_text(client, message)
        finally:
            client.active = False
            client.wake.set()
            self._disable_client_rtp(client)
            with self._clients_lock:
                if client in self._clients:
                    self._clients.remove(client)
            self._abort_connection(connection)
            if sender is not None:
                sender.join(timeout=1.0)
            LOGGER.info("phone video client disconnected: %s", client.address)

    def _tokens_required(self) -> bool:
        return bool(self.token_registry.required)

    def _token_authorized(self, supplied: str) -> bool:
        return bool(self.token_registry.verify_token(str(supplied or "")))

    def _handle_text(self, client: _Client, message: str) -> None:
        try:
            payload = json.loads(message)
        except (ValueError, TypeError):
            return
        if not isinstance(payload, dict):
            return
        kind = payload.get("type")
        if kind == "hello":
            client.info = payload
            LOGGER.info(
                "phone says hello: %s %sx%s sensor %s Hz",
                payload.get("name", "phone"),
                payload.get("width", "?"),
                payload.get("height", "?"),
                payload.get("sensor_hz", "?"),
            )
        elif kind == "ping":
            self._client_send_text(client, {"type": "pong", "t": payload.get("t")})
        elif kind == "stats":
            LOGGER.debug("phone stats: %s", payload)
        elif kind == "video_transport":
            transport = str(payload.get("transport", "") or "").strip().lower()
            if transport == "rtp_udp":
                try:
                    port = int(payload.get("port", 0))
                except (TypeError, ValueError, OverflowError):
                    port = 0
                remote = getattr(client.connection, "remote_address", None)
                host = ""
                if isinstance(remote, (tuple, list)) and remote:
                    host = str(remote[0])
                if 1 <= port <= 65535 and host:
                    self._enable_client_rtp(client, host, port)
                else:
                    LOGGER.warning(
                        "phone requested invalid RTP video endpoint %s:%s",
                        host,
                        port,
                    )
            elif transport in ("websocket", "ws", "tcp", ""):
                self._disable_client_rtp(client)
        elif kind == "video_fallback":
            # The phone has no decoder for the negotiated codec (or its
            # hardware decoder rejected the stream). Switch the whole session
            # to JPEG so every connected client keeps working.
            if self._encoder is not None:
                self._fallback_requested = True
                LOGGER.warning(
                    "phone requested JPEG fallback: %s",
                    payload.get("reason", "no compatible decoder"),
                )

    def _enable_client_rtp(self, client: _Client, host: str, port: int) -> None:
        try:
            sender = RtpUdpSender(
                (host, int(port)),
                payload_type=RTP_PAYLOAD_VIDEO,
                token=client.token,
                on_report=lambda report: self._record_client_rtp_report(client, report),
                on_keyframe_request=lambda frame_id: self._record_client_keyframe(
                    client, frame_id
                ),
            )
            sender.start()
        except Exception as exc:
            LOGGER.warning(
                "could not start RTP video sender to %s:%s: %s", host, port, exc
            )
            return
        old: Optional[Any] = None
        with client.rtp_lock:
            old = client.rtp_sender
            client.rtp_sender = sender
        if old is not None:
            try:
                old.close()
            except Exception:
                pass
        # Do not leave stale WebSocket frames queued for a client that is now
        # on the low-latency UDP path.
        while True:
            try:
                client.queue.get_nowait()
            except Empty:
                break
        LOGGER.info(
            "phone video switched to RTP/UDP: %s -> %s:%s",
            client.address,
            host,
            port,
        )

    def _disable_client_rtp(self, client: _Client) -> None:
        sender: Optional[Any] = None
        with client.rtp_lock:
            sender = client.rtp_sender
            client.rtp_sender = None
        if sender is not None:
            try:
                sender.close()
            except Exception:
                pass
            LOGGER.info("phone video RTP/UDP disabled: %s", client.address)

    def _record_client_rtp_report(self, client: _Client, report: Any) -> None:
        with client.rtp_lock:
            client.rtp_report = report

    def _record_client_keyframe(self, client: _Client, frame_id: int) -> None:
        with client.rtp_lock:
            client.rtp_keyframe_requests += 1

    def _control_send(self, connection, payload: dict) -> None:
        try:
            connection.send(json.dumps(payload, separators=(",", ":")))
        except Exception:
            pass

    def _abort_connection(self, connection) -> None:
        """Force-close a connection without waiting for a close handshake."""
        raw_socket = getattr(connection, "socket", None)
        shutdown = getattr(raw_socket, "shutdown", None)
        if callable(shutdown):
            try:
                shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        close_socket = getattr(connection, "close_socket", None)
        if callable(close_socket):
            try:
                close_socket()
                return
            except Exception:
                pass
        try:
            connection.close()
        except Exception:
            pass

    def _client_send_text(self, client: _Client, payload: dict) -> None:
        if not client.active:
            return
        try:
            text = json.dumps(payload, separators=(",", ":"))
        except Exception:
            return
        try:
            client.control.put_nowait(text)
        except Full:
            try:
                client.control.get_nowait()
            except Empty:
                pass
            try:
                client.control.put_nowait(text)
            except Full:
                return
        client.wake.set()

    def _client_sender(self, client: _Client) -> None:
        while self._running and client.active:
            item = None
            try:
                item = client.control.get_nowait()
            except Empty:
                try:
                    item = client.queue.get_nowait()
                except Empty:
                    client.wake.clear()
                    # Re-check after clearing to avoid missing a concurrent
                    # enqueue waking us between the get and the clear.
                    try:
                        item = client.control.get_nowait()
                    except Empty:
                        try:
                            item = client.queue.get_nowait()
                        except Empty:
                            client.wake.wait(0.5)
                            continue
            if not (self._running and client.active):
                break
            try:
                with client.send_lock:
                    if not (self._running and client.active):
                        break
                    client.connection.send(item)
            except Exception:
                client.active = False
                self._abort_connection(client.connection)
                break

    # ------------------------------------------------------------------
    # Capture thread
    # ------------------------------------------------------------------
    def _announce_format_if_needed(self) -> None:
        with self._format_lock:
            codec = self._codec
            csd = self._csd
            codec_changed = codec != self._announced_codec
            csd_changed = bool(csd) and csd != self._announced_csd
            if not codec_changed and not csd_changed:
                return
            self._announced_codec = codec
            self._announced_csd = csd
        self.broadcast_control(
            {
                "type": "video_config",
                "codec": codec,
                "csd": base64.b64encode(csd).decode("ascii") if csd else "",
            }
        )

    def _fallback_to_jpeg(self, error: str, message: str) -> None:
        self._fallback_requested = False
        self._encoder_error = error
        if self._encoder is not None:
            try:
                self._encoder.close()
            except Exception:
                pass
        self._encoder = None
        with self._format_lock:
            self._codec = "jpeg"
            self._csd = b""
            self._last_keyframe = None
        LOGGER.warning("%s", message)
        self._announce_format_if_needed()

    @staticmethod
    def _pipeline_eligible(
        source: VideoSource,
        encoder: Any,
        layout: str,
        width: int,
        height: int,
    ) -> bool:
        if encoder is None or layout not in ("mono", "sbs", "top_bottom"):
            return False
        if getattr(source, "name", "") == "test":
            return False
        if not callable(getattr(source, "read_frame_i420", None)):
            return False
        # VideoSource defines a generic JPEG read_encoded(); only overrides
        # (for example the OpenXR shim's pass-through capture) already yield
        # encoded frames and must stay off the raw I420 pipeline.
        read_encoded = getattr(type(source), "read_encoded", None)
        if (
            read_encoded is not None
            and read_encoded is not VideoSource.read_encoded
        ):
            return False
        if not bool(getattr(encoder, "_use_i420", False)):
            return False
        if not callable(getattr(encoder, "submit_payload", None)):
            return False
        if not callable(getattr(encoder, "collect_packets", None)):
            return False
        if (width & 1) != 0 or (height & 1) != 0:
            return False
        return (
            getattr(encoder, "width", width) == width
            and getattr(encoder, "height", height) == height
        )

    def _publish_encoded_packet(self, packet: Any) -> None:
        self._publish_encoded(
            packet.data,
            packet.width,
            packet.height,
            packet.codec,
            packet.keyframe,
            packet.timestamp,
        )

    def _capture_loop(self) -> None:
        source_config = self.config
        source: Optional[VideoSource] = None
        pipeline: Optional[_I420StreamPipeline] = None
        retry_time = 0.0
        period = 1.0 / max(1, int(source_config.fps))
        next_frame = time.monotonic()

        while not self._stop.is_set():
            if self._fallback_requested and self._encoder is not None:
                if pipeline is not None:
                    pipeline.stop()
                    pipeline = None
                self._fallback_to_jpeg(
                    "phone requested JPEG fallback",
                    "phone video switched to JPEG on phone request",
                )
            now = time.monotonic()
            if source is None and now >= retry_time:
                candidate: Optional[VideoSource] = None
                try:
                    candidate = create_source(
                        source_config, self.view_provider, self.capture_provider
                    )
                    candidate.open()
                except Exception as exc:
                    if candidate is not None:
                        try:
                            candidate.close()
                        except Exception:
                            pass
                    source = None
                    self._source = None
                    self._last_error = str(exc)
                    LOGGER.warning("video source unavailable: %s", exc)
                    retry_time = now + 1.0
                    self._stop.wait(0.2)
                    continue
                source = candidate
                self._source = source
                self._last_error = ""
                if self._encoder is None:
                    try:
                        encoder = create_stream_encoder(
                            source_config, self.frame_width, self.frame_height
                        )
                    except Exception as exc:
                        LOGGER.warning(
                            "video encoder unavailable, using JPEG: %s", exc
                        )
                        encoder = None
                    self._encoder = encoder
                    self._encoder_error = ""
                    with self._format_lock:
                        self._codec = (
                            encoder.codec if encoder is not None else "jpeg"
                        )
                        self._csd = b""
                        self._last_keyframe = None
                    self._announce_format_if_needed()
                self._video_ready.set()

            if source is None:
                self._stop.wait(0.1)
                continue

            if (
                self._encoder is not None
                and pipeline is None
                and self._pipeline_eligible(
                    source,
                    self._encoder,
                    self.layout,
                    self.frame_width,
                    self.frame_height,
                )
            ):
                candidate_pipeline = _I420StreamPipeline(
                    self._encoder, self._publish_encoded_packet
                )
                try:
                    candidate_pipeline.start()
                except Exception as exc:
                    candidate_pipeline.stop()
                    LOGGER.warning(
                        "could not start pipelined encoder: %s", exc
                    )
                else:
                    pipeline = candidate_pipeline

            handled = False
            if pipeline is not None:
                handled = True
                error = pipeline.error
                if not error:
                    started = time.perf_counter()
                    try:
                        frame = cast(Any, source).read_frame_i420(
                            self.layout,
                            self.width,
                            self.height,
                            annotate_eyes=source.name == "test",
                        )
                    except Exception as exc:
                        self._last_error = str(exc)
                        LOGGER.warning("video capture failed: %s", exc)
                        try:
                            source.close()
                        except Exception:
                            pass
                        source = None
                        self._source = None
                        retry_time = time.monotonic() + 1.0
                        continue
                    finish = time.perf_counter()
                    self._composed_frames += 1
                    self._prepare_ms = 0.9 * self._prepare_ms + 0.1 * (
                        (finish - started) * 1000.0
                    )
                    pipeline.submit(frame)
                    error = pipeline.error
                if error:
                    pipeline.stop()
                    pipeline = None
                    self._fallback_to_jpeg(
                        str(error),
                        f"hardware stream failed, falling back to JPEG: {error}",
                    )

            if not handled and self._encoder is not None:
                try:
                    started = time.perf_counter()
                    if hasattr(source, "read_frame_array"):
                        image = source.read_frame_array(
                            self.layout,
                            self.width,
                            self.height,
                            annotate_eyes=source.name == "test",
                        )
                    else:
                        image = source.read_frame(
                            self.layout,
                            self.width,
                            self.height,
                            annotate_eyes=source.name == "test",
                        )
                except Exception as exc:
                    self._last_error = str(exc)
                    LOGGER.warning("video capture failed: %s", exc)
                    try:
                        source.close()
                    except Exception:
                        pass
                    source = None
                    self._source = None
                    retry_time = time.monotonic() + 1.0
                    continue
                try:
                    packets = self._encoder.encode(image, timeout=0.05)
                except Exception as exc:
                    self._fallback_to_jpeg(
                        str(exc),
                        f"hardware stream failed, falling back to JPEG: {exc}",
                    )
                    packets = None
                if packets is not None:
                    finish = time.perf_counter()
                    self._composed_frames += 1
                    self._prepare_ms = 0.9 * self._prepare_ms + 0.1 * (
                        (finish - started) * 1000.0
                    )
                    # The encoder pipeline is a few frames deep. Keep
                    # capturing; packets arrive on later iterations.
                    for packet in packets:
                        self._publish_encoded(
                            packet.data,
                            packet.width,
                            packet.height,
                            packet.codec,
                            packet.keyframe,
                            packet.timestamp,
                        )
            elif not handled:
                try:
                    started = time.perf_counter()
                    encoded = source.read_encoded(
                        self.layout,
                        self.width,
                        self.height,
                        source_config.jpeg_quality,
                        annotate_eyes=source.name == "test",
                    )
                    finish = time.perf_counter()
                except Exception as exc:
                    self._last_error = str(exc)
                    LOGGER.warning("video capture failed: %s", exc)
                    try:
                        source.close()
                    except Exception:
                        pass
                    source = None
                    self._source = None
                    retry_time = time.monotonic() + 1.0
                    continue
                jpeg = encoded.jpeg
                if encoded.raw:
                    self._raw_frames += 1
                else:
                    self._composed_frames += 1
                    self._prepare_ms = 0.9 * self._prepare_ms + 0.1 * (
                        (finish - started) * 1000.0
                    )
                self._publish_encoded(
                    jpeg,
                    encoded.width,
                    encoded.height,
                    "jpeg",
                    True,
                    time.monotonic(),
                )

            next_frame += period
            delay = next_frame - time.monotonic()
            if delay > 0.0:
                self._stop.wait(delay)
            else:
                next_frame = time.monotonic()

        if pipeline is not None:
            pipeline.stop(timeout=1.0)
            pipeline = None
        if source is not None:
            source.close()
        self._source = None
        if self._encoder is not None:
            try:
                self._encoder.close()
            except Exception:
                pass
        self._encoder = None

    def _publish_encoded(
        self,
        payload: bytes,
        width: int,
        height: int,
        codec: str,
        keyframe: bool,
        timestamp: float,
    ) -> None:
        sequence = self._sequence
        self._sequence = (self._sequence + 1) & 0xFFFFFFFF
        packet = pack_video_frame(
            sequence,
            timestamp,
            layout_value(self.layout),
            width,
            height,
            payload,
            codec=codec,
            keyframe=keyframe,
        )
        self._frames += 1
        self._jpeg_bytes = len(payload)
        self._encoded_bytes += len(payload)
        if keyframe:
            self._keyframes += 1
            announce_csd = b""
            with self._format_lock:
                if codec in ("hevc", "h264") and not self._csd:
                    csd = parameter_sets(codec, payload)
                    if csd:
                        self._csd = csd
                        announce_csd = csd
                self._last_keyframe = packet
            if announce_csd:
                self._announce_format_if_needed()
        now = time.monotonic()
        if self._last_encode_time > 0.0:
            dt = now - self._last_encode_time
            if 1e-5 < dt < 2.0:
                instant = 1.0 / dt
                self._fps = (
                    instant
                    if self._fps <= 0.0
                    else 0.9 * self._fps + 0.1 * instant
                )
        self._last_encode_time = now
        self._broadcast(packet)

    def _broadcast(self, packet: bytes) -> None:
        with self._clients_lock:
            clients = list(self._clients)
        frame_id = self._sequence
        if len(packet) >= 12:
            frame_id = struct.unpack_from("<I", packet, 8)[0]
        now = time.monotonic()
        for client in clients:
            if not client.active:
                continue
            with client.rtp_lock:
                sender = client.rtp_sender
            if sender is not None:
                healthy = getattr(sender, "is_healthy", None)
                if callable(healthy) and not healthy(
                    now=now, timeout_s=self._RTP_FEEDBACK_TIMEOUT_S
                ):
                    LOGGER.warning(
                        "RTP video feedback from %s timed out, falling back to WebSocket",
                        client.address,
                    )
                    self._disable_client_rtp(client)
                    sender = None
            if sender is not None:
                try:
                    sender.send_frame(packet, frame_id)
                    continue
                except Exception as exc:
                    LOGGER.warning(
                        "RTP video send to %s failed, falling back to WebSocket: %s",
                        client.address,
                        exc,
                    )
                    self._disable_client_rtp(client)
            try:
                client.queue.get_nowait()
            except Empty:
                pass
            try:
                client.queue.put_nowait(packet)
            except Full:
                pass
            client.wake.set()

    # ------------------------------------------------------------------
    # Control and stats
    # ------------------------------------------------------------------
    def broadcast_control(self, payload: dict) -> int:
        """Send a JSON control message to every connected phone."""
        with self._clients_lock:
            clients = list(self._clients)
        for client in clients:
            self._client_send_text(client, payload)
        return len(clients)

    def recenter(self) -> int:
        return self.broadcast_control({"type": "recenter"})

    def stats(self) -> VideoStreamStats:
        with self._clients_lock:
            clients = len(self._clients)
        return VideoStreamStats(
            running=self._running,
            clients=clients,
            frames=self._frames,
            fps=self._fps,
            jpeg_bytes=self._jpeg_bytes,
            last_error=self._last_error,
            source=self.config.capture_source,
            layout=self.layout,
            width=self.frame_width,
            height=self.frame_height,
            per_eye_width=self.width,
            per_eye_height=self.height,
            local_port=self._local_port,
            raw_frames=self._raw_frames,
            composed_frames=self._composed_frames,
            prepare_ms=self._prepare_ms,
            codec=self._codec,
            encoded_bytes=self._encoded_bytes,
            keyframes=self._keyframes,
            encoder_error=self._encoder_error,
        )
