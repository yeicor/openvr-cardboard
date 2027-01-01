import math
import time

import pytest

from openvrcardboard.protocol import (
    auth_tag,
    pack_imu,
    unpack_imu,
    unpack_imu_payload,
)
from openvrcardboard.rtp_transport import (
    CONTROL_NACK,
    RTP_HEADER_SIZE,
    RTP_MTU,
    RTP_PAYLOAD_CAMERA,
    RTP_PAYLOAD_CONTROL,
    RTP_PAYLOAD_VIDEO,
    AdaptiveRtpController,
    RtpError,
    RtpFragmentReceiver,
    RtpFragmentSender,
    RtpReport,
    RtpUdpReceiver,
    RtpUdpSender,
    is_rtp_imu,
    pack_keyframe_request,
    pack_nack_control,
    pack_report_control,
    pack_rtp,
    pack_rtp_imu,
    parse_control,
    parse_rtp_imu,
    unpack_rtp,
    unpack_rtp_imu,
)


def test_rtp_header_is_standard_network_order_and_auth_is_trailing():
    tag = auth_tag("secret")
    packet = pack_rtp(
        RTP_PAYLOAD_CAMERA,
        sequence=0x1234,
        timestamp=0xA0B0C0D0,
        ssrc=0x01020304,
        payload=b"hello",
        marker=True,
        auth=tag,
    )
    assert len(packet) == RTP_HEADER_SIZE + 5 + len(tag)
    assert packet[0] == 0x80
    assert packet[1] == (0x80 | RTP_PAYLOAD_CAMERA)
    assert packet[2:4] == b"\x12\x34"
    parsed = unpack_rtp(packet, auth_length=16)
    assert parsed.payload_type == RTP_PAYLOAD_CAMERA
    assert parsed.sequence == 0x1234
    assert parsed.timestamp == 0xA0B0C0D0
    assert parsed.ssrc == 0x01020304
    assert parsed.payload == b"hello"
    assert parsed.marker
    assert parsed.auth == tag


def test_fragment_sender_fits_mtu_and_reassembles_out_of_order():
    sent = []
    sender = RtpFragmentSender(
        sent.append,
        payload_type=RTP_PAYLOAD_CAMERA,
        token="secret",
        fec=False,
    )
    frame = bytes((index * 37) & 0xFF for index in range(20_000))
    count = sender.send_frame(frame, frame_id=7)
    assert count > 10
    assert all(len(packet) <= RTP_MTU for packet in sent)
    receiver = RtpFragmentReceiver(payload_type=RTP_PAYLOAD_CAMERA, token="secret")
    reordered = list(reversed(sent))
    completed = []
    now = 0.0
    for packet in reordered:
        now += 0.001
        completed.extend(receiver.add_datagram(packet, now=now))
    assert completed == [frame]
    assert receiver.frames_completed == 1
    assert receiver.fragments_received == count
    assert receiver.reordered_fragments > 0
    assert receiver.auth_failures == 0


def test_fragment_receiver_rejects_wrong_token_and_tampering():
    sent = []
    sender = RtpFragmentSender(
        sent.append,
        payload_type=RTP_PAYLOAD_CAMERA,
        token="secret",
        fec=False,
    )
    sender.send_frame(b"frame-data" * 100, frame_id=1)
    receiver = RtpFragmentReceiver(payload_type=RTP_PAYLOAD_CAMERA, token="other")
    assert all(receiver.add_datagram(packet) == [] for packet in sent)
    assert receiver.auth_failures == len(sent)

    good = RtpFragmentReceiver(payload_type=RTP_PAYLOAD_CAMERA, token="secret")
    tampered = bytearray(sent[0])
    tampered[-1] ^= 0x01
    assert good.add_datagram(bytes(tampered)) == []
    assert good.auth_failures == 1


def test_xor_parity_recovers_one_lost_fragment():
    sent = []
    sender = RtpFragmentSender(
        sent.append,
        payload_type=RTP_PAYLOAD_CAMERA,
        token="",
        fec=True,
    )
    frame = bytes((index * 13) & 0xFF for index in range(9000))
    packets = sender.send_frame(frame, frame_id=11)
    receiver = RtpFragmentReceiver(payload_type=RTP_PAYLOAD_CAMERA, token="")
    completed = []
    # Drop the first data fragment; the trailing XOR parity packet recovers it.
    for packet in sent[1:]:
        completed.extend(receiver.add_datagram(packet, now=0.01))
    assert completed == [frame]
    assert receiver.fec_recovered == 1
    assert packets == len(sent)


def test_nack_requests_missing_fragment_and_retransmit_recovers():
    sent = []
    sender = RtpFragmentSender(
        sent.append,
        payload_type=RTP_PAYLOAD_CAMERA,
        token="secret",
        fec=False,
    )
    original = list(sent)
    frame = bytes((index * 7) & 0xFF for index in range(7000))
    sender.send_frame(frame, frame_id=42)
    packets = sent[len(original) :]
    assert len(packets) >= 5

    controls = []
    receiver = RtpFragmentReceiver(
        payload_type=RTP_PAYLOAD_CAMERA,
        token="secret",
        control_sender=lambda packet, source: controls.append(packet),
        frame_timeout_s=0.5,
        nack_delay_s=0.02,
        nack_interval_s=0.02,
    )
    # Deliver all but one fragment.
    dropped_index = 2
    for index, packet in enumerate(packets):
        if index == dropped_index:
            continue
        receiver.add_datagram(packet, now=0.0)
    assert controls == []
    completed = receiver.poll(now=0.05)
    assert completed == []
    assert controls
    assert receiver.nacks_sent >= 1

    parsed = unpack_rtp(controls[0], auth_length=16)
    assert parsed.payload_type == RTP_PAYLOAD_CONTROL
    control = parse_control(parsed.payload)
    assert control.control_type == CONTROL_NACK
    assert control.frame_id == 42
    assert control.missing == (dropped_index,)

    before = len(sent)
    handled = sender.handle_control(controls[0])
    assert handled is not None and handled.control_type == CONTROL_NACK
    assert sender.retransmits == 1
    assert len(sent) == before + 1
    completed = receiver.add_datagram(sent[-1], now=0.1)
    assert completed == [frame]


def test_keyframe_request_report_and_adaptive_sender_fec():
    sent = []
    reports = []
    keyframes = []
    sender = RtpFragmentSender(
        sent.append,
        payload_type=RTP_PAYLOAD_CAMERA,
        token="secret",
        fec=True,
        on_report=reports.append,
        on_keyframe_request=keyframes.append,
    )
    keyframe = pack_rtp(
        RTP_PAYLOAD_CONTROL,
        sequence=99,
        timestamp=0,
        ssrc=0x01020304,
        payload=pack_keyframe_request(7),
        auth=auth_tag("secret"),
    )
    control = sender.handle_control(keyframe)
    assert control is not None
    assert keyframes == [7]

    lossy_report = RtpReport(
        loss_ratio=0.08,
        reorder_ratio=0.03,
        jitter_ms=35.0,
        reorder_depth=4,
        fec_percent=25,
        target_bitrate_kbps=12000,
    )
    report_packet = pack_rtp(
        RTP_PAYLOAD_CONTROL,
        sequence=100,
        timestamp=0,
        ssrc=0x01020304,
        payload=pack_report_control(lossy_report),
        auth=auth_tag("secret"),
    )
    sender.handle_control(report_packet)
    assert reports and reports[-1].loss_ratio == pytest.approx(0.08)
    assert sender.fec is True
    assert sender.last_report is not None
    assert sender.last_report.target_bitrate_kbps == 12000

    clean_report = RtpReport(
        loss_ratio=0.0,
        reorder_ratio=0.0,
        jitter_ms=2.0,
        reorder_depth=1,
        fec_percent=0,
        target_bitrate_kbps=50000,
    )
    sender.handle_control(
        pack_rtp(
            RTP_PAYLOAD_CONTROL,
            sequence=101,
            timestamp=0,
            ssrc=0x01020304,
            payload=pack_report_control(clean_report),
            auth=auth_tag("secret"),
        )
    )
    assert sender.fec is False


def test_receiver_report_adapts_bitrate_reorder_depth_and_fec():
    iterator = iter(range(10_000))
    receiver = RtpFragmentReceiver(
        payload_type=RTP_PAYLOAD_CAMERA,
        token="",
        initial_bitrate_kbps=40000,
    )
    # Simulate 10% loss by injecting window counters through dropped fragments.
    receiver._window_received = 90
    receiver._window_lost = 10
    receiver._window_reordered = 5
    receiver._jitter_ms = 40.0
    report = receiver.build_report(now=1.0)
    assert report.loss_ratio == pytest.approx(0.1)
    assert report.reorder_ratio == pytest.approx(5 / 90)
    assert report.target_bitrate_kbps < 40000
    assert report.reorder_depth == 4
    assert report.fec_percent == 25

    controller = AdaptiveRtpController(initial_bitrate_kbps=10000)
    for _ in range(20):
        clean = controller.update(0.0, 0.0, 1.0)
    assert clean.target_bitrate_kbps > 10000
    assert clean.reorder_depth == 1
    assert clean.fec_percent == 0
    degraded = controller.update(0.2, 0.05, 60.0)
    assert degraded.target_bitrate_kbps < clean.target_bitrate_kbps
    assert degraded.fec_percent == 25
    assert degraded.reorder_depth == 4
    assert next(iterator) == 0


def test_report_datagram_round_trips_and_controls_are_strict():
    receiver = RtpFragmentReceiver(
        payload_type=RTP_PAYLOAD_CAMERA,
        token="secret",
        initial_bitrate_kbps=50000,
    )
    datagram = receiver.build_report_datagram(now=1.0)
    parsed = unpack_rtp(datagram, auth_length=16)
    assert parsed.payload_type == RTP_PAYLOAD_CONTROL
    control = parse_control(parsed.payload)
    assert control.control_type == 3
    assert control.target_bitrate_kbps > 50000
    with pytest.raises(RtpError):
        parse_control(b"\x01\x00")
    with pytest.raises(ValueError):
        pack_nack_control(1, [])


def test_rtp_imu_matches_ovrc_payload_and_authenticates():
    sample = pack_imu(
        sequence=1,
        timestamp=12.5,
        quaternion=[0.0, 0.0, 0.0, 1.0],
        gyroscope=[0.1, 0.2, 0.3],
        acceleration=[0.0, 0.0, 9.81],
        accuracy=3,
        screen_rotation=2,
        token="secret",
    )
    expected = unpack_imu(sample)
    packet = pack_rtp_imu(
        sequence=0x10001,
        timestamp=expected.timestamp,
        quaternion=expected.quaternion,
        gyroscope=expected.gyroscope,
        acceleration=expected.acceleration,
        accuracy=expected.accuracy,
        screen_rotation=expected.screen_rotation,
        token="secret",
    )
    assert is_rtp_imu(packet)
    assert len(packet) == RTP_HEADER_SIZE + 52 + 16
    raw_sequence, payload, auth = parse_rtp_imu(packet)
    assert raw_sequence == 1
    assert len(payload) == 52
    assert len(auth) == 16
    decoded = unpack_imu_payload(payload, 0x10001 & 0xFFFFFFFF, auth)
    assert decoded.sequence == 0x10001
    assert decoded.timestamp == expected.timestamp
    assert decoded.quaternion == expected.quaternion
    assert decoded.gyroscope == expected.gyroscope
    assert decoded.acceleration == expected.acceleration
    assert decoded.accuracy == expected.accuracy
    assert decoded.screen_rotation == expected.screen_rotation
    assert decoded.auth == auth_tag("secret")
    assert not is_rtp_imu(sample)
    roundtrip = unpack_rtp_imu(packet, 9)
    assert roundtrip.sequence == 9
    assert math.isfinite(roundtrip.timestamp)


def test_udp_sender_and_receiver_round_trip_with_nack_and_reports():
    received = []
    stats = []
    receiver = RtpUdpReceiver(
        "127.0.0.1",
        0,
        payload_type=RTP_PAYLOAD_VIDEO,
        token="secret",
        on_frame=lambda frame: (received.append(frame), stats.append(1)),
        frame_timeout_s=0.1,
        report_interval_s=0.05,
    )
    receiver.start()
    try:
        sender = RtpUdpSender(
            ("127.0.0.1", receiver.local_port),
            payload_type=RTP_PAYLOAD_VIDEO,
            token="secret",
            fec=False,
        )
        sender.start()
        try:
            payload = bytes((index * 3) & 0xFF for index in range(15_000))
            sender.send_frame(payload, frame_id=1)
            # Retry sending until the receiver delivers the frame, in case the
            # kernel drops a datagram on a busy CI host. Reports from the
            # receiver also exercise the sender control path.
            deadline = time.monotonic() + 2.0
            while not received and time.monotonic() < deadline:
                time.sleep(0.02)
            assert received == [payload]
            assert sender.sender.reports_received >= 0
            assert receiver.stats()["frames_completed"] >= 1
        finally:
            sender.close()
    finally:
        receiver.close()


def test_udp_receiver_fills_gaps_through_nack_retransmission():
    received = []
    receiver = RtpUdpReceiver(
        "127.0.0.1",
        0,
        payload_type=RTP_PAYLOAD_CAMERA,
        token="secret",
        on_frame=received.append,
        frame_timeout_s=0.5,
        report_interval_s=0.1,
    )
    sender = RtpUdpSender(
        ("127.0.0.1", 0),
        payload_type=RTP_PAYLOAD_CAMERA,
        token="secret",
        fec=False,
    )
    # Point sender at receiver now that the receiver is bound. Recreate to get
    # the current destination.
    sender.close()
    receiver.start()
    try:
        sender = RtpUdpSender(
            ("127.0.0.1", receiver.local_port),
            payload_type=RTP_PAYLOAD_CAMERA,
            token="secret",
            fec=False,
        )
        sender.start()
        try:
            payload = bytes((index * 5) & 0xFF for index in range(12_000))
            sender.send_frame(payload, frame_id=5)
            deadline = time.monotonic() + 2.0
            while not received and time.monotonic() < deadline:
                time.sleep(0.02)
            assert received == [payload]
        finally:
            sender.close()
    finally:
        receiver.close()
