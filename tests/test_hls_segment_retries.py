import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from curl_cffi.requests import Cookies
from curl_cffi.requests.exceptions import ConnectionError as CurlConnectionError, Timeout as CurlTimeout

from base_api import BaseCore, DownloadConfigHLS
from base_api.modules.config import RuntimeConfig


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "body", "attempts", "expected_calls"), [
    (404, b"missing", 4, 1),
    (503, b"busy", 4, 4),
    (503, b"busy", 1, 1),
    (200, b"", 3, 3),
])
async def test_segment_uses_one_request_budget(tmp_path, monkeypatch, status, body, attempts, expected_calls):
    config = RuntimeConfig()
    config.request_attempts = attempts
    config.request_retry_initial_delay = config.request_retry_jitter = 0
    core = BaseCore(config)
    request = AsyncMock(return_value=SimpleNamespace(
        status_code=status, content=body, headers={"content-type": "text/plain"},
    ))
    core.session = SimpleNamespace(headers={}, cookies=Cookies(), request=request)
    monkeypatch.setattr(core, "get_segments", AsyncMock(return_value=["https://cdn.test/segment"]))
    path = tmp_path / "output.ts"
    report = await core.download(DownloadConfigHLS(
        quality="best", path=str(path), m3u8_base_url="fixture", return_report=True,
    ))
    assert (report.status, report.missing) == ("failed", [0])
    assert not path.exists()
    assert request.await_count == expected_calls


@pytest.mark.asyncio
async def test_silent_segment_retries_early_then_uses_full_timeout():
    arrivals = []
    first_closed = asyncio.Event()
    loop = asyncio.get_running_loop()

    async def serve(reader, writer):
        try:
            await reader.readuntil(b"\r\n\r\n")
            arrivals.append(loop.time())
            if len(arrivals) == 1:
                await reader.read()
                first_closed.set()
                return
            # This succeeds only if the early stall threshold was removed on retry.
            await asyncio.sleep(2.5)
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: video/mp2t\r\n"
                         b"Content-Length: 2\r\nConnection: close\r\n\r\nok")
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    config = RuntimeConfig()
    config.http_version = "v1"
    config.request_attempts = 2
    config.request_retry_initial_delay = config.request_retry_max_delay = 10
    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/segment"
    async with server, BaseCore(config) as core:
        assert await asyncio.wait_for(core.download_segment(url, timeout=10), 8) == (url, b"ok", True)
        await asyncio.wait_for(first_closed.wait(), 1)
    assert len(arrivals) == 2
    assert arrivals[1] - arrivals[0] < 4


@pytest.mark.asyncio
async def test_progressing_segment_can_take_longer_than_stall_window():
    requests = 0

    async def serve(reader, writer):
        nonlocal requests
        try:
            await reader.readuntil(b"\r\n\r\n")
            requests += 1
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: video/mp2t\r\n"
                         b"Content-Length: 8192\r\nConnection: close\r\n\r\n")
            for index in range(4):
                if index:
                    await asyncio.sleep(0.4)
                writer.write(b"x" * 2048)
                await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    config = RuntimeConfig()
    config.http_version = "v1"
    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/segment"
    async with server, BaseCore(config) as core:
        assert await core.download_segment(url, timeout=5) == (url, b"x" * 8192, True)
    assert requests == 1


@pytest.mark.asyncio
async def test_rate_limit_with_stalled_error_body_keeps_retry_after(monkeypatch):
    core = BaseCore(RuntimeConfig())
    url = "https://cdn.test/segment"
    limited = SimpleNamespace(status_code=429, content=b"", headers={"Retry-After": "7"})
    success = SimpleNamespace(status_code=200, content=b"ok", headers={})
    request = AsyncMock(side_effect=[CurlTimeout("timed out receiving body", response=limited), success])
    core.session = SimpleNamespace(headers={}, cookies=Cookies(), request=request)
    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep)

    assert await core.download_segment(url, timeout=10) == (url, b"ok", True)
    assert request.await_count == 2
    sleep.assert_awaited_once_with(7.0)


@pytest.mark.asyncio
async def test_stop_during_silent_segment_does_not_send_a_retry(monkeypatch, tmp_path):
    started = asyncio.Event()
    cancelled = asyncio.Event()
    stop = asyncio.Event()

    async def stalled(**kwargs):
        started.set()
        try:
            await asyncio.Future()
        finally:
            cancelled.set()

    core = BaseCore(RuntimeConfig())
    request = AsyncMock(side_effect=stalled)
    core.session = SimpleNamespace(headers={}, cookies=Cookies(), request=request)
    monkeypatch.setattr(core, "get_segments", AsyncMock(return_value=["https://cdn.test/segment"]))
    config = DownloadConfigHLS(quality="best", path=str(tmp_path / "out.ts"), m3u8_base_url="fixture",
                               return_report=True, stop_event=stop)
    download = asyncio.create_task(core.download(config))
    await asyncio.wait_for(started.wait(), 1)
    stop.set()
    report = await asyncio.wait_for(download, 1)
    assert report.status == "cancelled"
    assert cancelled.is_set()
    request.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(("stall_timeout", "expected_delays"), [(1, [0, 3]), (0, [3, 3])])
async def test_only_first_connection_failure_skips_backoff(monkeypatch, stall_timeout, expected_delays):
    config = RuntimeConfig()
    config.hls_initial_stall_timeout = stall_timeout
    config.request_attempts = 3
    config.request_retry_initial_delay = config.request_retry_max_delay = 3
    config.request_retry_jitter = 0
    core = BaseCore(config)
    url = "https://cdn.test/segment"
    success = SimpleNamespace(status_code=200, content=b"ok", headers={})
    core.session = SimpleNamespace(headers={}, cookies=Cookies(), request=AsyncMock(side_effect=[
        CurlConnectionError("connection reset"), CurlConnectionError("connection reset"), success,
    ]))
    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep)

    assert await core.download_segment(url, timeout=10) == (url, b"ok", True)
    assert [call.args[0] for call in sleep.await_args_list] == expected_delays
