import os
import asyncio

from dataclasses import dataclass
from typing import Dict, Any, Callable, Literal, Iterable
from base_api.modules.type_hints import ResultOrder, ErrorMode, RetryPolicy, ErrorHandler

type callback_hint = Callable[[int, int], None] | None
type possible_qualities = Literal["hd", "sd", "144p", "240p", "360p", "480p", "540p", "720p", "1080p", "1440p", "2160p",
                                   "best", "worst", "half"]

type possible_qualities_int = Literal[144, 240, 360, 480, 540, 720, 1080, 1440, 2160]


class RuntimeConfig:
    def __init__(self) -> None:
        self.response_cache_size_bytes: int = 32 * 1024 * 1024
        self.response_cache_ttl: float = 300.0
        self.segment_cache_size_bytes: int = 8 * 1024 * 1024
        self.segment_cache_ttl: float = 300.0
        self.hls_initial_stall_timeout: int = 1  # Seconds. Zero disables early retry.
        self.request_attempts: int = 4
        self.request_retry_initial_delay: float = 0.5
        self.request_retry_max_delay: float = 30.0
        self.request_multiplier: float = 2.0
        self.request_retry_jitter: float = 0.5
        self.request_delay: int = 0
        self.timeout: int = 20
        self.max_bandwidth_mb: float| None = None # Set speed limit in megabytes per second e.g, 2.0, 3.5 etc...
        self.proxy = None
        self.http_version: str = "v2" # "v3 = HTTP/3.0, v2 = HTTP/2.0, v1 = HTTP/1.1
        self.dns_over_https: str | None = None
        self.impersonation: str = "chrome"
        self.custom_ja3: str | None = None # Absolutely only for advanced users, research before you use this!!!
        self.proxy_auth: str | None = None
        self.verify_ssl: bool = True
        self.trust_env: bool = False
        self.cookies: Dict[str, str] | None = None
        self.locale: str = "en-US,en;q=0.9" # If you override this, it could change regexes and thus make stuff not work...
        self.max_workers_download: int = 20
        self.videos_concurrency: int = 5
        self.pages_concurrency: int = 2
        self.interface: str | None = None # IP Address of the network interface you want to bind to
        self.ffmpeg_path: str | None = None # Optional explicit path to an FFmpeg executable
        self.ip_resolve: int | None = (
            int(os.environ["CURL_IPRESOLVE"])
            if "CURL_IPRESOLVE" in os.environ and os.environ["CURL_IPRESOLVE"].isdigit()
            else None
        ) # Optional: 1 = IPv4, 2 = IPv6, None = default dual-stack (IPv4/IPv6)


config = RuntimeConfig()


@dataclass
class BaseConfigDownload:
    quality: possible_qualities | possible_qualities_int
    path: Any = "./"
    callback: callback_hint = None
    no_title: bool = False
    stop_event: asyncio.Event | None = None
    metadata: Any = None
    thumbnail: Any = None
    metadata_written: bool = False


@dataclass
class DownloadConfigHLS(BaseConfigDownload):
    m3u8_base_url: Any = None
    remux: bool = False
    start_segment: int = 0
    segment_state_path: str | None = None
    segment_dir: str | None = None
    return_report: bool = False
    cleanup_on_stop: bool = True
    keep_segment_dir: bool = False
    callback_remux: callback_hint = None


@dataclass
class DownloadConfigRAW(BaseConfigDownload):
    allow_multipart: bool = True
    max_workers: int = 5
    read_timeout: float = 120.0
    chunk_size: int = 1024
    max_retries: int = 5
    resume_state_path: str | None = None


@dataclass
class IteratorConfig:
    max_page_concurrency: int | None = None
    max_item_concurrency: int | None = None
    max_pending_items: int | None = None

    extract_in_thread: bool = True
    order: ResultOrder | str = ResultOrder.COMPLETION
    page_error_mode: ErrorMode | str = ErrorMode.YIELD
    item_error_mode: ErrorMode | str = ErrorMode.YIELD
    page_retry: RetryPolicy | None = None
    item_retry: RetryPolicy | None = None
    page_error_handler: ErrorHandler | None = None
    item_error_handler: ErrorHandler | None = None

    load_specific_fields: Iterable[str] = ()
    load_specific_sources: Iterable[str] = ()

    _page_request_method: str = "GET"
    _item_url_key: str = "url"


    def resolve(self, runtime_config: RuntimeConfig) -> "IteratorConfig":
        """
        Creates a resolved copy of IteratorConfig where any unassigned (None)
        concurrency values are pulled live from runtime_config.
        """

        _retry_policy = RetryPolicy(
            max_attempts=runtime_config.request_attempts,
            base_delay=runtime_config.request_retry_initial_delay,
            multiplier=runtime_config.request_multiplier,
            max_delay=runtime_config.request_retry_max_delay,
            jitter=runtime_config.request_retry_jitter
        )

        return IteratorConfig(
            max_page_concurrency=(
                self.max_page_concurrency
                if self.max_page_concurrency is not None
                else runtime_config.pages_concurrency
            ),
            max_item_concurrency=(
                self.max_item_concurrency
                if self.max_item_concurrency is not None
                else runtime_config.videos_concurrency
            ),
            max_pending_items=self.max_pending_items,
            extract_in_thread=self.extract_in_thread,
            order=self.order,
            page_error_mode=self.page_error_mode,
            item_error_mode=self.item_error_mode,


            page_retry=(self.page_retry if self.page_retry is not None else _retry_policy),
            item_retry=(self.item_retry if self.item_retry is not None else _retry_policy),
            page_error_handler=self.page_error_handler,
            item_error_handler=self.item_error_handler,
            load_specific_fields=self.load_specific_fields,
            load_specific_sources=self.load_specific_sources,
            _page_request_method=self._page_request_method,
            _item_url_key=self._item_url_key,
        )


def make_iterator_config(
    load_specific_sources: tuple[str, ...] = ("html",),
    *,
    max_item_concurrency: int | None = None,
    max_page_concurrency: int | None = None,
    page_request_method: str = "GET",
    page_error_mode: ErrorMode = ErrorMode.SKIP,
    item_error_mode: ErrorMode = ErrorMode.SKIP,
    item_error_handler: ErrorHandler | None = None,
    page_error_handler: ErrorHandler | None = None,
    item_retry: RetryPolicy | None = None,
    page_retry: RetryPolicy | None = None,
    item_url_key: str = "url",
    order: ResultOrder = ResultOrder.ORIGINAL,
    extract_in_thread: bool = True,
    load_specific_fields: tuple[str, ...] = (),
) -> IteratorConfig:
    """Create an IteratorConfig with sensible defaults for scrapers."""
    return IteratorConfig(
        max_item_concurrency=max_item_concurrency,
        max_page_concurrency=max_page_concurrency,
        load_specific_sources=load_specific_sources,
        load_specific_fields=load_specific_fields,
        extract_in_thread=extract_in_thread,
        order=order,
        page_error_mode=page_error_mode,
        item_error_mode=item_error_mode,
        item_retry=item_retry,
        page_retry=page_retry,
        item_error_handler=item_error_handler,
        page_error_handler=page_error_handler,
        _page_request_method=page_request_method,
        _item_url_key=item_url_key,
    )


async def default_on_error(context: Any) -> Any:
    """Default scrape error handler: skips gone/not found resources and retries others."""
    from base_api.modules.type_hints import ErrorAction
    from base_api.modules.errors import is_resource_gone

    error = getattr(context, "error", context)
    if is_resource_gone(error):
        return ErrorAction.SKIP
    return ErrorAction.RETRY

