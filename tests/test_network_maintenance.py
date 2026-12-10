import asyncio
from dataclasses import dataclass
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import AsyncMock

import pytest

from base_api import (
    BaseCore, BaseMedia, DownloadConfigHLS, LoaderConfigurationError, MediaLoadErrors, media_field,
)
from base_api.modules.config import RuntimeConfig
from base_api.modules.logger import get_logger, log_context


@dataclass(kw_only=True)
class DependentMedia(BaseMedia):
    title: str = media_field("html")
    duration: int = media_field("api")
    loader_methods: ClassVar = {"html": "load_html", "api": "load_api"}
    html_dependency: str = "api"
    api_dependency: str = ""

    async def load_html(self):
        await self.load_sources(self.html_dependency)
        return {"title": "loaded"}

    async def load_api(self):
        if self.api_dependency:
            await self.load_sources(self.api_dependency)
        return {"duration": 12}


@pytest.mark.asyncio
@pytest.mark.parametrize("concurrent", [False, True])
async def test_loader_cycles_fail_and_are_retryable(concurrent):
    media = DependentMedia(url="local", core=object())
    if concurrent:
        media.api_dependency = "html"
        sources = ("html", "api")
    else:
        media.html_dependency = "html"
        sources = ("html",)

    with pytest.raises((LoaderConfigurationError, MediaLoadErrors)) as caught:
        await asyncio.wait_for(media.load_sources(*sources), timeout=1)
    errors = getattr(caught.value, "errors", (caught.value,))
    assert all(isinstance(exc, LoaderConfigurationError) and "Circular" in str(exc) for exc in errors)

    media.html_dependency, media.api_dependency = "api", ""
    await media.load_sources("html", "api")
    assert (media.title, media.duration) == ("loaded", 12)


@pytest.mark.asyncio
async def test_session_keeps_cookie_scope_on_wire_and_in_cache():
    async def echo_cookie(reader, writer):
        request = await reader.readuntil(b"\r\n\r\n")
        cookie = next((line[8:] for line in request.splitlines() if line.lower().startswith(b"cookie: ")), b"")
        writer.write(b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: text/plain\r\n"
                     + f"Content-Length: {len(cookie)}\r\n\r\n".encode() + cookie)
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    server = await asyncio.start_server(echo_cookie, "127.0.0.1", 0)
    base = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
    config = RuntimeConfig()
    config.http_version = "v1"
    async with server, BaseCore(config) as core:
        jar = core.session.cookies
        jar.set("session", "one", domain="127.0.0.1", path="/account")
        jar.set("session", "elsewhere", domain="example.test", path="/")
        assert await core.fetch_text(base + "/account") == "session=one"
        assert await core.fetch_text(base + "/public", cookies={"view": "mobile"}) == "view=mobile"
        jar.set("session", "two", domain="127.0.0.1", path="/account")
        assert await core.fetch_text(base + "/account") == "session=two"
        assert core.total_requests == 3


@pytest.mark.asyncio
async def test_slow_first_hls_segment_bounds_requests_and_preserves_order(tmp_path, monkeypatch):
    core = BaseCore(RuntimeConfig())
    urls = [str(i) for i in range(50)]
    monkeypatch.setattr(core, "get_segments", AsyncMock(return_value=urls))
    release = asyncio.Event()
    second_started = asyncio.Event()
    started = []

    async def segment(url, *_):
        started.append(url)
        if url == "0":
            await release.wait()
        else:
            second_started.set()
        return url, (url + ",").encode(), True

    monkeypatch.setattr(core, "download_segment", segment)
    core.configuration.max_workers_download = 2
    path = tmp_path / "out.ts"
    config = DownloadConfigHLS(quality="best", path=str(path), m3u8_base_url="local")
    task = asyncio.create_task(core.download(config))
    try:
        await asyncio.wait_for(second_started.wait(), timeout=1)
        await asyncio.sleep(0)
        assert len([t for t in asyncio.all_tasks() if t.get_name().startswith("hls-segment-")]) <= 2
        assert started == ["0", "1"]
    finally:
        release.set()
        await asyncio.wait_for(task, timeout=5)
    assert path.read_text() == "".join(url + "," for url in urls)


def test_log_preserves_percent_encoded_context_and_call_site(caplog):
    logger = get_logger(__name__)
    url = "https://example.test/a%20b"
    with log_context(url=url):
        logger.warning("Loading")
        logger.warning("Loading %s", "video")
        logger.warning("Loading %(title)s", {"title": "video"})
    assert [r.getMessage() for r in caplog.records] == [
        f"[class=- url={url}] {msg}" for msg in ("Loading", "Loading video", "Loading video")
    ]
    assert all(r.funcName == "test_log_preserves_percent_encoded_context_and_call_site" for r in caplog.records)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_leader", [False, True])
async def test_coalesced_request_cancellation_and_reuse(monkeypatch, cancel_leader):
    core = BaseCore(RuntimeConfig())
    url = "https://example.test/"
    started = asyncio.Event()
    release = asyncio.Event()

    async def request(*args, **kwargs):
        started.set()
        await release.wait()
        return SimpleNamespace(content=b"ok", encoding="utf-8", headers={}, url=url)

    transport = AsyncMock(side_effect=request)
    monkeypatch.setattr(core, "request", transport)
    async with core:
        leader = asyncio.create_task(core.fetch_text(url))
        await asyncio.wait_for(started.wait(), timeout=1)
        follower = asyncio.create_task(core.fetch_text(url))
        await asyncio.sleep(0)
        (leader if cancel_leader else follower).cancel()
        release.set()
        leader_result, follower_result = await asyncio.wait_for(
            asyncio.gather(leader, follower, return_exceptions=True), timeout=1,
        )
        assert isinstance(follower_result, asyncio.CancelledError)
        if cancel_leader:
            assert isinstance(leader_result, asyncio.CancelledError)
        else:
            assert leader_result == "ok"
        assert await core.fetch_text(url) == "ok"
        assert transport.await_count == (2 if cancel_leader else 1)
