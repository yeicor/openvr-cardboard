
import os
from types import SimpleNamespace

import pytest

from openvrcardboard import gpu
from openvrcardboard.config import PhoneConfig
from openvrcardboard.encoder import (
    EncoderError,
    FfmpegVideoEncoder,
    IvfDemuxer,
    TsDemuxer,
    _is_keyframe,
    choose_stream_codec,
    create_stream_encoder,
    parameter_sets,
    select_stream_encoder,
)
from openvrcardboard.gpu import GpuCapabilities


def _ts_packet(
    pid: int,
    payload: bytes,
    start: bool,
    counter: int,
    random_access: bool = False,
) -> bytes:
    if random_access:
        header = bytes(
            (
                0x47,
                (0x40 if start else 0x00) | ((pid >> 8) & 0x1F),
                pid & 0xFF,
                0x30 | (counter & 0x0F),
                0x01,
                0x40,
            )
        )
    else:
        header = bytes(
            (
                0x47,
                (0x40 if start else 0x00) | ((pid >> 8) & 0x1F),
                pid & 0xFF,
                0x10 | (counter & 0x0F),
            )
        )
    return (header + payload)[:188].ljust(188, b"\xFF")


def _section(table_id: int, body: bytes) -> bytes:
    length = len(body) + 4
    return bytes((table_id, 0xB0 | ((length >> 8) & 0x0F), length & 0xFF)) + body


def _crc32(data: bytes) -> bytes:
    crc = 0xFFFFFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ 0xEDB88320 if crc & 1 else crc >> 1
    return (crc ^ 0xFFFFFFFF).to_bytes(4, "big")


def _pat(pmt_pid: int = 0x1000) -> bytes:
    body = (1).to_bytes(2, "big") + b"\xC1\x00\x00" + (1).to_bytes(2, "big") + (
        0xE000 | pmt_pid
    ).to_bytes(2, "big")
    return _section(0x00, body + _crc32(b"\x00" + body))


def _pmt(video_pid: int = 0x0101) -> bytes:
    body = (
        (1).to_bytes(2, "big")
        + b"\xC1\x00\x00"
        + (0xE000 | video_pid).to_bytes(2, "big")
        + b"\xF0\x00"
        + bytes((0x24,))
        + (0xE000 | video_pid).to_bytes(2, "big")
        + b"\xF0\x00"
    )
    return _section(0x02, body + _crc32(b"\x02" + body))


def _pes(payload: bytes, flags2: int = 0x00) -> bytes:
    return (
        b"\x00\x00\x01\xE0\x00\x00\x80"
        + bytes((flags2, 0x00))
        + payload
    )


def test_ts_demuxer_returns_annex_b_units_and_keyframes():
    demuxer = TsDemuxer()
    pat = _ts_packet(0, b"\x00" + _pat(), True, 0)
    pmt = _ts_packet(0x1000, b"\x00" + _pmt(), True, 0)
    keyframe = b"\x00\x00\x00\x01\x26\x01\xAA"
    delta = b"\x00\x00\x00\x01\x02\x01\xBB"
    first = _ts_packet(0x0101, _pes(keyframe), True, 0, random_access=True)
    second = _ts_packet(0x0101, _pes(delta), True, 1)
    units = demuxer.feed(pat + pmt + first + second)
    assert len(units) == 1
    data, key = units[0]
    assert key is True
    assert data.startswith(b"\x00\x00\x00\x01\x26")
    assert demuxer.flush()[0][1] is False


def test_ts_demuxer_does_not_treat_pes_pts_flag_as_keyframe():
    demuxer = TsDemuxer()
    pat = _ts_packet(0, b"\x00" + _pat(), True, 0)
    pmt = _ts_packet(0x1000, b"\x00" + _pmt(), True, 0)
    frame = b"\x00\x00\x00\x01\x02\x01\xBB"
    packet = _ts_packet(0x0101, _pes(frame, flags2=0x40), True, 0)
    units = demuxer.feed(pat + pmt + packet)
    assert units == []
    flushed = demuxer.flush()
    assert len(flushed) == 1
    assert flushed[0][0].startswith(frame)
    assert flushed[0][1] is False


def _ts_video_stream():
    pat = _ts_packet(0, b"\x00" + _pat(), True, 0)
    pmt = _ts_packet(0x1000, b"\x00" + _pmt(), True, 0)
    keyframe = b"\x00\x00\x00\x01\x26\x01\xAA"
    second_frame = b"\x00\x00\x00\x01\x02\x01\xBB"
    third_frame = b"\x00\x00\x00\x01\x02\x01\xCC"
    first = _ts_packet(0x0101, _pes(keyframe), True, 0, random_access=True)
    second = _ts_packet(0x0101, _pes(second_frame), True, 1)
    third = _ts_packet(0x0101, _pes(third_frame), True, 2)
    return pat + pmt + first + second + third, keyframe, second_frame, third_frame


def test_ts_demuxer_resynchronises_after_a_garbage_prefix():
    stream, keyframe, second_frame, third_frame = _ts_video_stream()
    demuxer = TsDemuxer()
    units = demuxer.feed(b"\x00\x47\x11garbage-prefix\xFF" + stream)
    assert len(units) == 2
    assert units[0][0].startswith(keyframe)
    assert units[1][0].startswith(second_frame)
    assert [key for _data, key in units] == [True, False]
    flushed = demuxer.flush()
    assert len(flushed) == 1
    assert flushed[0][0].startswith(third_frame)
    assert flushed[0][1] is False


def test_ts_demuxer_ignores_false_sync_bytes_in_garbage():
    stream, keyframe, second_frame, third_frame = _ts_video_stream()
    # A false 0x47 near the front does not line up with another sync byte 188
    # bytes later, so it must be skipped in favour of the real packet start.
    demuxer = TsDemuxer()
    units = demuxer.feed(b"\x47\x00\x01\x02\x03" + stream)
    assert len(units) == 2
    assert units[0][0].startswith(keyframe)
    assert units[1][0].startswith(second_frame)
    flushed = demuxer.flush()
    assert len(flushed) == 1
    assert flushed[0][0].startswith(third_frame)


def test_ts_demuxer_resynchronises_across_small_chunks():
    stream, keyframe, second_frame, third_frame = _ts_video_stream()
    payload = b"\x00\x01\x02" + stream
    demuxer = TsDemuxer()
    units = []
    for index in range(0, len(payload), 7):
        units.extend(demuxer.feed(payload[index : index + 7]))
    assert len(units) == 2
    assert units[0][0].startswith(keyframe)
    assert units[1][0].startswith(second_frame)
    flushed = demuxer.flush()
    assert len(flushed) == 1
    assert flushed[0][0].startswith(third_frame)


def test_ts_demuxer_resynchronises_after_a_lost_byte():
    pat = _ts_packet(0, b"\x00" + _pat(), True, 0)
    pmt = _ts_packet(0x1000, b"\x00" + _pmt(), True, 0)
    first_frame = b"\x00\x00\x00\x01\x26\x01\xAA"
    second_frame = b"\x00\x00\x00\x01\x02\x01\xBB"
    third_frame = b"\x00\x00\x00\x01\x02\x01\xCC"
    first = _ts_packet(0x0101, _pes(first_frame), True, 0, random_access=True)
    second = _ts_packet(0x0101, _pes(second_frame), True, 1)
    third = _ts_packet(0x0101, _pes(third_frame), True, 2)
    # Drop the sync byte of the second packet; the second access unit is lost
    # but the following packet must resynchronise without reordering bytes.
    demuxer = TsDemuxer()
    units = demuxer.feed(pat + pmt + first + second[1:] + third)
    assert len(units) == 1
    assert units[0][0].startswith(first_frame)
    flushed = demuxer.flush()
    assert len(flushed) == 1
    assert flushed[0][0].startswith(third_frame)


def test_ts_demuxer_reassembles_multi_packet_access_units():
    demuxer = TsDemuxer()
    pat = _ts_packet(0, b"\x00" + _pat(), True, 0)
    pmt = _ts_packet(0x1000, b"\x00" + _pmt(), True, 0)
    payload = (bytes(range(256)) * 2 + b"\x01" * 31)[:541]
    assert len(_pes(payload)) == 182 + 184 * 2
    pes = _pes(payload)
    # The keyframe packet has a two-byte adaptation field header, leaving 182
    # payload bytes; continuation packets carry the full 184 bytes.
    first = _ts_packet(0x0101, pes[:182], True, 0, random_access=True)
    second = _ts_packet(0x0101, pes[182:366], False, 1)
    other = _ts_packet(0x0999, b"\x55" * 184, False, 0)
    third = _ts_packet(0x0101, pes[366:], False, 2)
    next_frame = b"\x00\x00\x00\x01\x02\x01\xBB" + b"\xCC" * 168
    assert len(_pes(next_frame)) == 184
    fourth = _ts_packet(0x0101, _pes(next_frame), True, 3)
    units = demuxer.feed(pat + pmt + first + second + other + third + fourth)
    assert units == [(payload, True)]
    flushed = demuxer.flush()
    assert flushed == [(next_frame, False)]


def test_ts_demuxer_rejects_a_malformed_section_length():
    demuxer = TsDemuxer()
    # A zero section_length must not be interpreted as a negative slice that
    # lets arbitrary trailing payload bytes masquerade as a PAT program entry.
    malformed_pat = b"\x00\xB0\x00" + b"\x00" * 5 + b"\x00\x01\xE0\x00"
    pat = _ts_packet(0, b"\x00" + malformed_pat, True, 0)
    pmt = _ts_packet(0x1000, b"\x00" + _pmt(), True, 0)
    video = b"\x00\x00\x00\x01\x26\x01\xAA"
    packet = _ts_packet(0x0101, _pes(video), True, 0, random_access=True)
    assert demuxer.feed(pat + pmt + packet) == []
    assert demuxer.flush() == []


def test_ivf_demuxer_handles_partial_frames():
    header = b"DKIF" + (0).to_bytes(2, "little") + (32).to_bytes(2, "little")
    header += b"AV01" + bytes(20)
    frames = [b"\x0A" * 5, b"\x0B" * 9]
    payload = header
    for frame in frames:
        payload += len(frame).to_bytes(4, "little") + b"\x00" * 8 + frame
    demuxer = IvfDemuxer()
    units = []
    for index in range(0, len(payload), 7):
        units.extend(demuxer.feed(payload[index : index + 7]))
    assert units == frames


def test_ivf_demuxer_rejects_zero_sized_frame():
    header = b"DKIF" + (0).to_bytes(2, "little") + (32).to_bytes(2, "little")
    header += b"AV01" + bytes(20)
    demuxer = IvfDemuxer()
    with pytest.raises(EncoderError, match="invalid IVF frame size 0"):
        demuxer.feed(header + (0).to_bytes(4, "little") + bytes(8))


def test_parameter_sets_extracts_vps_sps_pps():
    hevc = (
        b"\x00\x00\x00\x01\x40\x01VPS"
        b"\x00\x00\x00\x01\x42\x01SPS"
        b"\x00\x00\x00\x01\x44\x01PPS"
        b"\x00\x00\x00\x01\x26\x01IDR"
    )
    result = parameter_sets("hevc", hevc)
    assert b"VPS" in result and b"SPS" in result and b"PPS" in result
    assert b"IDR" not in result
    assert _is_keyframe("hevc", hevc)

    h264 = (
        b"\x00\x00\x01\x67SPS"
        b"\x00\x00\x01\x68PPS"
        b"\x00\x00\x01\x65IDR"
    )
    result = parameter_sets("h264", h264)
    assert b"SPS" in result and b"PPS" in result and b"IDR" not in result
    assert _is_keyframe("h264", h264)


def test_choose_stream_codec_respects_configuration(monkeypatch):
    caps = GpuCapabilities(
        available=True,
        name="Test GPU",
        ffmpeg="/usr/bin/ffmpeg",
        encoders={"hevc_nvenc", "av1_nvenc", "libx264"},
    )
    monkeypatch.setattr(
        "openvrcardboard.encoder.detect_gpu", lambda: caps
    )
    assert choose_stream_codec(PhoneConfig(codec="auto"))[0] == "hevc"
    assert choose_stream_codec(PhoneConfig(codec="av1"))[0] == "av1"
    assert choose_stream_codec(PhoneConfig(codec="h264"))[0] == "h264"
    assert choose_stream_codec(PhoneConfig(codec="jpeg"))[0] == "jpeg"

    unavailable = GpuCapabilities(
        available=False,
        ffmpeg="/usr/bin/ffmpeg",
        encoders={"libx264"},
        reason="no GPU",
    )
    monkeypatch.setattr(
        "openvrcardboard.encoder.detect_gpu", lambda: unavailable
    )
    codec, reason = choose_stream_codec(PhoneConfig(codec="auto"))
    assert codec == "jpeg"
    assert "no GPU" in reason
    # Auto still prefers JPEG, but an explicit H.264 request can use the CPU.
    assert choose_stream_codec(PhoneConfig(codec="h264"))[0] == "h264"
    assert choose_stream_codec(PhoneConfig(codec="h264", encoder="nvenc"))[0] == "jpeg"


def test_x264_selection_is_explicit_and_h264_only(monkeypatch):
    caps = GpuCapabilities(
        available=False,
        ffmpeg="/usr/bin/ffmpeg",
        encoders={"libx264"},
        reason="no NVIDIA GPU",
    )
    monkeypatch.setattr("openvrcardboard.encoder.detect_gpu", lambda: caps)
    selection = select_stream_encoder(PhoneConfig(codec="auto", encoder="x264"))
    assert selection.codec == "h264"
    assert selection.encoder == "libx264"
    assert "CPU" in selection.reason
    assert select_stream_encoder(PhoneConfig(codec="hevc", encoder="x264")).codec == "jpeg"

    missing = GpuCapabilities(available=False, ffmpeg="/usr/bin/ffmpeg", reason="no encoder")
    monkeypatch.setattr("openvrcardboard.encoder.detect_gpu", lambda: missing)
    selection = select_stream_encoder(PhoneConfig(codec="h264", encoder="x264"))
    assert selection.codec == "jpeg"
    assert "libx264" in selection.reason


def test_create_stream_encoder_closes_encoder_when_startup_fails(monkeypatch):
    caps = GpuCapabilities(
        available=True,
        ffmpeg="/usr/bin/ffmpeg",
        encoders={"hevc_nvenc"},
    )
    closed = []

    class FailingEncoder:
        def __init__(self, *args, **kwargs):
            pass

        def wait_ready(self):
            raise EncoderError("startup failed")

        def close(self):
            closed.append(True)

    monkeypatch.setattr("openvrcardboard.encoder.detect_gpu", lambda: caps)
    monkeypatch.setattr(
        "openvrcardboard.encoder.FfmpegVideoEncoder", FailingEncoder
    )
    assert create_stream_encoder(PhoneConfig(codec="hevc"), 640, 360) is None
    assert closed == [True]


def test_cpu_encoder_command_uses_libx264_realtime_options():
    encoder = FfmpegVideoEncoder(
        "h264",
        640,
        360,
        30,
        bitrate_mbps=8,
        ffmpeg="/bin/true",
        encoder="libx264",
    )
    command = encoder._command()
    assert "libx264" in command
    assert "ultrafast" in command
    assert "zerolatency" in command
    assert "-rc" not in command
    assert "-x264-params" in command
    assert any("repeat-headers=1" in argument for argument in command)


def test_encoder_prepare_buffer_handles_arrays_and_images():
    import numpy as np
    from PIL import Image

    encoder = FfmpegVideoEncoder(
        "h264",
        4,
        2,
        15,
        bitrate_mbps=1,
        ffmpeg="/bin/true",
        encoder="libx264",
    )
    encoder._use_i420 = False
    array = np.arange(4 * 2 * 3, dtype=np.uint8).reshape(2, 4, 3)
    assert bytes(encoder._prepare_buffer(array)) == array.tobytes()
    assert bytes(encoder._prepare_buffer(Image.fromarray(array, mode="RGB"))) == array.tobytes()
    rgba = np.dstack([array, np.full((2, 4, 1), 255, dtype=np.uint8)])
    assert bytes(encoder._prepare_buffer(rgba)) == array.tobytes()
    gray = array[:, :, 0]
    expected = np.repeat(gray[:, :, None], 3, axis=2)
    assert bytes(encoder._prepare_buffer(gray)) == expected.tobytes()

    cropped = np.full((3, 6, 3), 7, dtype=np.uint8)
    prepared = np.frombuffer(encoder._prepare_buffer(cropped), dtype=np.uint8)
    assert prepared.reshape(2, 4, 3).tolist() == cropped[:2, :4].tolist()


def test_encoder_submit_payload_and_collect_packets(monkeypatch):
    import io
    import time

    from openvrcardboard import encoder as encoder_module
    from openvrcardboard.encoder import EncoderError

    class FakeProcess:
        def __init__(self, stdin):
            self.stdin = stdin
            self.stdout = io.BytesIO(b"")
            self.stderr = io.BytesIO(b"")

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

        def terminate(self):
            pass

        def kill(self):
            pass

    stdin = io.BytesIO()
    process = FakeProcess(stdin)
    monkeypatch.setattr(
        encoder_module.subprocess, "Popen", lambda *args, **kwargs: process
    )
    encoder = FfmpegVideoEncoder(
        "h264",
        320,
        180,
        15,
        ffmpeg="/fake/ffmpeg",
        encoder="libx264",
    )
    try:
        encoder.start()
        encoder.submit_payload(memoryview(b"raw-i420-frame"))
        assert stdin.getvalue() == b"raw-i420-frame"
        packet = SimpleNamespace(
            data=b"encoded",
            width=320,
            height=180,
            codec="h264",
            keyframe=True,
            timestamp=time.monotonic(),
        )
        encoder._queue.put_nowait(packet)
        assert encoder.collect_packets(timeout=0.01) == [packet]
        assert encoder.collect_packets(timeout=0.0) == []
    finally:
        encoder.close()
    assert stdin.closed

    class BrokenStdin:
        closed = False

        def write(self, payload):
            raise BrokenPipeError("closed pipe")

        def flush(self):
            pass

        def close(self):
            self.closed = True

    stdin = BrokenStdin()
    process = FakeProcess(stdin)
    monkeypatch.setattr(
        encoder_module.subprocess, "Popen", lambda *args, **kwargs: process
    )
    encoder = FfmpegVideoEncoder(
        "h264",
        320,
        180,
        15,
        ffmpeg="/fake/ffmpeg",
        encoder="libx264",
    )
    try:
        encoder.start()
        with pytest.raises(EncoderError, match="ffmpeg input closed"):
            encoder.submit_payload(b"payload")
    finally:
        encoder.close()


def test_encoder_restart_clears_stale_packets_and_errors(monkeypatch):
    import io

    from openvrcardboard import encoder as encoder_module
    from openvrcardboard.encoder import EncoderError

    class FakeProcess:
        def __init__(self, stdin):
            self.stdin = stdin
            self.stdout = io.BytesIO(b"")
            self.stderr = io.BytesIO(b"")

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

        def terminate(self):
            pass

        def kill(self):
            pass

    class BrokenStdin:
        closed = False

        def write(self, payload):
            raise BrokenPipeError("closed pipe")

        def flush(self):
            pass

        def close(self):
            self.closed = True

    processes = []

    def fake_popen(*args, **kwargs):
        stdin = BrokenStdin() if not processes else io.BytesIO()
        process = FakeProcess(stdin)
        processes.append(process)
        return process

    monkeypatch.setattr(encoder_module.subprocess, "Popen", fake_popen)
    encoder = FfmpegVideoEncoder(
        "h264",
        320,
        180,
        15,
        ffmpeg="/fake/ffmpeg",
        encoder="libx264",
    )
    try:
        encoder.start()
        with pytest.raises(EncoderError, match="ffmpeg input closed"):
            encoder.submit_payload(b"payload")
        assert encoder.error
        encoder._queue.put_nowait(SimpleNamespace(data=b"stale"))
        encoder.close()
        assert processes[0].stdin.closed
        assert encoder.collect_packets() == []

        encoder.start()
        assert len(processes) == 2
        assert encoder.error == ""
        assert encoder.collect_packets() == []
        encoder.submit_payload(b"fresh")
        assert processes[1].stdin.getvalue() == b"fresh"
    finally:
        encoder.close()
    assert processes[1].stdin.closed


def test_encoder_start_and_close_are_serialized(monkeypatch):
    import io
    import threading

    from openvrcardboard import encoder as encoder_module

    started = []

    class FakeProcess:
        def __init__(self):
            self.stdin = io.BytesIO()
            self.stdout = io.BytesIO(b"")
            self.stderr = io.BytesIO(b"")

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

        def terminate(self):
            pass

        def kill(self):
            pass

    def fake_popen(*args, **kwargs):
        process = FakeProcess()
        started.append(process)
        return process

    monkeypatch.setattr(encoder_module.subprocess, "Popen", fake_popen)
    encoder = FfmpegVideoEncoder(
        "h264",
        320,
        180,
        15,
        ffmpeg="/fake/ffmpeg",
        encoder="libx264",
    )
    barrier = threading.Barrier(4)
    errors = []

    def start():
        try:
            barrier.wait(timeout=2.0)
            encoder.start()
        except BaseException as exc:  # pragma: no cover - assertion aid
            errors.append(exc)

    threads = [threading.Thread(target=start) for _ in range(4)]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=2.0)
        assert not errors
        assert len(started) == 1
    finally:
        encoder.close()
    assert started[0].stdin.closed


def test_encoder_cleans_up_if_reader_thread_fails_to_start(monkeypatch):
    import io

    from openvrcardboard import encoder as encoder_module

    class FakeProcess:
        def __init__(self):
            self.stdin = io.BytesIO()
            self.stdout = io.BytesIO(b"")
            self.stderr = io.BytesIO(b"")

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

        def terminate(self):
            pass

        def kill(self):
            pass

    class FailingThread:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            raise RuntimeError("cannot start reader")

    process = FakeProcess()
    monkeypatch.setattr(
        encoder_module.subprocess, "Popen", lambda *args, **kwargs: process
    )
    monkeypatch.setattr(encoder_module.threading, "Thread", FailingThread)
    encoder = FfmpegVideoEncoder(
        "h264",
        320,
        180,
        15,
        ffmpeg="/fake/ffmpeg",
        encoder="libx264",
    )
    with pytest.raises(RuntimeError, match="cannot start reader"):
        encoder.start()
    assert encoder._process is None
    assert encoder._reader is None
    assert process.stdin.closed


def test_cpu_encoder_produces_annex_b_h264_access_units():
    ffmpeg = gpu.find_ffmpeg()
    if not ffmpeg:
        pytest.skip("ffmpeg is not available")
    if "libx264" not in gpu._query_encoders(ffmpeg)[0]:
        pytest.skip("ffmpeg has no libx264 encoder")
    import time as _time

    import numpy as np

    encoder = FfmpegVideoEncoder(
        "h264", 320, 180, 15, bitrate_mbps=2, ffmpeg=ffmpeg, encoder="libx264"
    )
    packets = []
    try:
        encoder.wait_ready()
        for index in range(40):
            image = np.zeros((180, 320, 3), dtype=np.uint8)
            image[:, :] = (index * 5) % 256
            image[:, : 160] = (20, 40, 180)
            packets.extend(encoder.encode(image, timeout=0.2))
            _time.sleep(0.01)
        deadline = _time.monotonic() + 5.0
        while not packets and _time.monotonic() < deadline:
            packets.extend(encoder.encode(image, timeout=0.2))
    finally:
        encoder.close()
    assert packets, encoder.error or "no H.264 packets were produced"
    assert any(packet.keyframe for packet in packets)
    keyframe = next(packet for packet in packets if packet.keyframe)
    assert b"\x00\x00\x00\x01" in keyframe.data or b"\x00\x00\x01" in keyframe.data
    assert _is_keyframe("h264", keyframe.data)
    assert parameter_sets("h264", packets[-1].data) or any(
        parameter_sets("h264", packet.data) for packet in packets
    )


def test_gpu_detection_uses_nvenc_capabilities(monkeypatch):
    monkeypatch.delenv("OPENVRCARDBOARD_DISABLE_GPU", raising=False)
    monkeypatch.setattr(gpu, "find_ffmpeg", lambda configured="": "/fake/ffmpeg")
    monkeypatch.setattr(
        gpu, "_query_nvidia", lambda: ("RTX Test", "999.1", 16384, "")
    )
    monkeypatch.setattr(
        gpu,
        "_query_encoders",
        lambda path: ({"hevc_nvenc", "av1_nvenc", "h264_nvenc"}, ""),
    )
    gpu.reset_cache()
    try:
        caps = gpu.detect_gpu(refresh=True)
        assert caps.available
        assert caps.name == "RTX Test"
        assert caps.memory_mb == 16384
        assert caps.supports("hevc")
        assert caps.best_codec() == "hevc"
        assert "NVENC" in caps.summary()
    finally:
        gpu.reset_cache()


def test_gpu_detection_cache_tracks_cuda_disable_environment(monkeypatch):
    monkeypatch.delenv("OPENVRCARDBOARD_DISABLE_GPU", raising=False)
    monkeypatch.delenv("OPENVRCARDBOARD_DISABLE_CUDA", raising=False)
    monkeypatch.setattr(gpu, "find_ffmpeg", lambda configured="": "/fake/ffmpeg")
    monkeypatch.setattr(
        gpu, "_query_nvidia", lambda: ("RTX Test", "999.1", 16384, "")
    )
    monkeypatch.setattr(
        gpu,
        "_query_encoders",
        lambda path: ({"hevc_nvenc"}, ""),
    )
    monkeypatch.setattr(
        gpu,
        "cuda_extension_status",
        lambda: (
            (False, "disabled")
            if os.environ.get("OPENVRCARDBOARD_DISABLE_CUDA") == "1"
            else (True, "")
        ),
    )
    gpu.reset_cache()
    try:
        assert gpu.detect_gpu().cuda
        monkeypatch.setenv("OPENVRCARDBOARD_DISABLE_CUDA", "1")
        caps = gpu.detect_gpu()
        assert not caps.cuda
        assert not caps.cuda_decoder
        assert "disabled" in caps.cuda_reason
    finally:
        gpu.reset_cache()


def test_gpu_detection_can_be_disabled_by_environment(monkeypatch):
    monkeypatch.setenv("OPENVRCARDBOARD_DISABLE_GPU", "1")
    caps = gpu.detect_gpu()
    assert not caps.available
    assert "disabled" in caps.reason.lower()


def test_bundled_ffmpeg_uses_imageio_fallback(monkeypatch, tmp_path):
    import sys
    import types

    fake = tmp_path / "ffmpeg"
    fake.write_text("#!/bin/sh\n", encoding="utf-8")
    fake.chmod(0o755)
    module = types.SimpleNamespace(get_ffmpeg_exe=lambda: str(fake))
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", module)
    monkeypatch.delenv("OPENVRCARDBOARD_FFMPEG", raising=False)
    monkeypatch.setattr(gpu.shutil, "which", lambda name: None)
    monkeypatch.setattr(sys, "_MEIPASS", "", raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "app"))
    assert gpu.find_ffmpeg() == str(fake)


def test_find_ffmpeg_prefers_an_explicit_path(monkeypatch, tmp_path):
    import sys

    fake = tmp_path / "custom-ffmpeg"
    fake.write_text("#!/bin/sh\n", encoding="utf-8")
    fake.chmod(0o755)
    monkeypatch.setattr(gpu.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", None)
    assert gpu.find_ffmpeg(str(fake)) == str(fake)
    assert gpu.find_ffmpeg(str(tmp_path / "missing")) == "/usr/bin/ffmpeg"


def test_ffmpeg_encoder_rejects_unknown_codec():
    with pytest.raises(Exception):
        FfmpegVideoEncoder("vp9", 640, 360, 30)


def test_encoder_reader_uses_bounded_large_reads_and_preserves_order():
    import io

    stream, keyframe, second_frame, third_frame = _ts_video_stream()
    chunks = [stream[index : index + 400] for index in range(0, len(stream), 400)]
    read_sizes = []

    class RecordingStdout:
        def read(self, size):
            read_sizes.append(size)
            return chunks.pop(0) if chunks else b""

    process = SimpleNamespace(stdout=RecordingStdout(), stderr=io.BytesIO(b""))
    encoder = FfmpegVideoEncoder(
        "h264",
        320,
        180,
        15,
        ffmpeg="/fake/ffmpeg",
        encoder="libx264",
    )
    encoder._process = process
    try:
        encoder._read_loop()
        packets = []
        while True:
            try:
                packets.append(encoder._queue.get_nowait())
            except Exception:
                break
        assert read_sizes and all(size >= 188 * 128 for size in read_sizes)
        assert len(packets) == 3
        assert packets[0].data.startswith(keyframe)
        assert packets[0].keyframe is True
        assert packets[1].data.startswith(second_frame)
        assert packets[2].data.startswith(third_frame)
        assert encoder._process is process
        assert encoder._stderr == ""
    finally:
        encoder._process = None
