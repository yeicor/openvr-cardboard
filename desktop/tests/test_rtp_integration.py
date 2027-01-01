"""End-to-end RTP/UDP integration tests for the desktop services."""

import json
import socket
import time

from openvrcardboard.config import PhoneConfig
from openvrcardboard.pairing import TokenRegistry
from openvrcardboard.phone_camera import PhoneCameraReceiver, pack_camera_frame
from openvrcardboard.phone_link import PhoneImuReceiver
from openvrcardboard.protocol import VideoLayout, unpack_video_frame_details
from openvrcardboard.rtp_transport import (
    RTP_PAYLOAD_CAMERA,
    RTP_PAYLOAD_VIDEO,
    RtpUdpReceiver,
    RtpUdpSender,
    pack_rtp_imu,
)
from openvrcardboard.video_server import VideoStreamServer


def _wait_until(predicate, timeout=3.0, interval=0.02):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


def test_video_server_streams_rtp_udp_and_receives_feedback():
    from websockets.sync.client import connect

    token = "secret"
    config = PhoneConfig(
        video_enabled=True,
        video_port=0,
        layout="mono",
        capture_source="test",
        test_pattern="grid",
        width=80,
        height=60,
        fps=20,
    )
    server = VideoStreamServer(
        config,
        host="127.0.0.1",
        token_registry=TokenRegistry([token]),
    )
    frames = []
    receiver = RtpUdpReceiver(
        "127.0.0.1",
        0,
        payload_type=RTP_PAYLOAD_VIDEO,
        token=token,
        on_frame=frames.append,
        report_interval_s=0.05,
    )
    server.start(timeout=5.0)
    receiver.start()
    try:
        with connect(
            f"ws://127.0.0.1:{server.local_port}/video?token={token}",
            open_timeout=2.0,
        ) as connection:
            welcome = json.loads(connection.recv(timeout=2.0))
            assert welcome["type"] == "welcome"
            assert welcome["video_transport"] == "rtp_udp"
            assert welcome["imu_transport"] == "rtp_udp"
            assert welcome["rtp_mtu"] == 1200
            connection.send(
                json.dumps(
                    {
                        "type": "video_transport",
                        "transport": "rtp_udp",
                        "port": receiver.local_port,
                    }
                )
            )
            assert _wait_until(lambda: frames)
            layout, width, height, _sequence, _stamp, _payload, *_ = (
                unpack_video_frame_details(frames[-1])
            )
            assert (width, height) == (80, 60)
            assert layout == int(VideoLayout.MONO)

            assert _wait_until(
                lambda: any(
                    client.rtp_sender is not None
                    and client.rtp_sender.sender.reports_received > 0
                    for client in server._clients
                )
            )
    finally:
        receiver.close()
        server.stop()


def test_video_server_falls_back_to_websocket_when_rtp_feedback_stops():
    from websockets.sync.client import connect

    config = PhoneConfig(
        video_enabled=True,
        video_port=0,
        layout="mono",
        capture_source="test",
        test_pattern="grid",
        width=80,
        height=60,
        fps=30,
    )
    server = VideoStreamServer(config, host="127.0.0.1")
    server._RTP_FEEDBACK_TIMEOUT_S = 0.05
    sink = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sink.bind(("127.0.0.1", 0))
    sink.settimeout(0.2)
    sink_port = sink.getsockname()[1]
    server.start(timeout=5.0)
    try:
        with connect(
            f"ws://127.0.0.1:{server.local_port}/video",
            open_timeout=2.0,
        ) as connection:
            assert json.loads(connection.recv(timeout=2.0))["type"] == "welcome"
            connection.send(
                json.dumps(
                    {
                        "type": "video_transport",
                        "transport": "rtp_udp",
                        "port": sink_port,
                    }
                )
            )
            # The client socket is live but deliberately never replies, so
            # the sender must notice the missing feedback.
            sink.recvfrom(4096)
            assert _wait_until(
                lambda: all(client.rtp_sender is None for client in server._clients)
            )
            deadline = time.monotonic() + 3.0
            fallback_frame = None
            while time.monotonic() < deadline:
                message = connection.recv(timeout=2.0)
                if isinstance(message, bytes):
                    fallback_frame = message
                    break
            assert fallback_frame is not None
            unpack_video_frame_details(fallback_frame)
    finally:
        sink.close()
        server.stop()


def test_phone_camera_receives_rtp_frames_and_checks_auth():
    from websockets.sync.client import connect

    token = "shared-token"
    config = PhoneConfig(camera_enabled=True, camera_port=0)
    receiver = PhoneCameraReceiver(
        config,
        host="127.0.0.1",
        token_registry=TokenRegistry([token]),
    )
    received = []
    receiver._handle_binary = lambda data, connection, session=0: received.append(
        bytes(data)
    )
    receiver.start()
    sender = None
    try:
        with connect(
            f"ws://127.0.0.1:{receiver.local_port}/camera?token={token}",
            open_timeout=5.0,
            close_timeout=2.0,
        ) as connection:
            welcome = json.loads(connection.recv(timeout=2.0))
            assert welcome["type"] == "camera_welcome"
            assert welcome["camera_transport"] == "rtp_udp"
            udp_port = welcome["camera_udp_port"]
            assert udp_port > 0

            bad_sender = RtpUdpSender(
                ("127.0.0.1", udp_port),
                payload_type=RTP_PAYLOAD_CAMERA,
                token="wrong-token",
            )
            bad_sender.start()
            try:
                packet = pack_camera_frame(
                    1, 1.0, 1280, 720, b"\x00\x00\x01\x65one", True
                )
                bad_sender.send_frame(packet, frame_id=1)
                time.sleep(0.15)
                assert received == []
            finally:
                bad_sender.close()

            sender = RtpUdpSender(
                ("127.0.0.1", udp_port),
                payload_type=RTP_PAYLOAD_CAMERA,
                token=token,
            )
            sender.start()
            packet = pack_camera_frame(
                2, 2.0, 1280, 720, b"\x00\x00\x01\x65two" + b"x" * 5000, True
            )
            sender.send_frame(packet, frame_id=2)
            assert _wait_until(lambda: received)
            assert received[-1] == packet
            assert _wait_until(lambda: sender.sender.reports_received > 0)
    finally:
        if sender is not None:
            sender.close()
        receiver.stop()


def test_phone_imu_receiver_accepts_rtp_imu_and_unwraps_sequence():
    samples = []
    receiver = PhoneImuReceiver(
        port=0,
        on_sample=samples.append,
        token_registry=TokenRegistry(["secret"]),
    )
    address = ("192.168.1.30", 5555)
    try:
        values = dict(
            timestamp=10.0,
            quaternion=[0.0, 0.0, 0.0, 1.0],
            gyroscope=[0.1, 0.2, 0.3],
            acceleration=[0.0, 0.0, 9.81],
            accuracy=3,
            screen_rotation=2,
        )
        bad = pack_rtp_imu(sequence=1, token="wrong", **values)
        assert receiver.handle_datagram(bad, address, now=10.0) is False

        first = pack_rtp_imu(sequence=65535, token="secret", **values)
        assert receiver.handle_datagram(first, address, now=10.0) is True
        receiver.flush(11.0)
        assert [sample.sequence for sample in samples] == [65535]

        second_values = dict(values, timestamp=10.1)
        second = pack_rtp_imu(sequence=65536, token="secret", **second_values)
        assert receiver.handle_datagram(second, address, now=10.1) is True
        receiver.flush(11.0)
        assert [sample.sequence for sample in samples] == [65535, 65536]
        assert samples[-1].screen_rotation == 2
        assert samples[-1].accuracy == 3
    finally:
        receiver.stop()
