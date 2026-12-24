# 5.1.0 — 2026-12-24

- Use `await core.prepare_raw_download(url)` to fetch file headers ahead of a new RAW transfer. The core can reuse a successful HEAD response once within 20 seconds. Resuming a partial file still checks the server for current validators, size and range support.
- Load a single media source through its existing shared task without scheduling an extra task. The new `probe_renditions` helper checks up to three player sources at once and preserves their order.
- Keep available video grid fields, resolve relative uploader links and support optional uploader IDs, view counts and rating percentages. Missing optional fields stay absent so detail loaders can fill them later.
- Preserve specific download exceptions and their original causes when adding provider and watch-page context. Cancellation still propagates unchanged.

# 5.0.0 — 2026-12-10

- HLS segments share one HTTP attempt budget per segment. The first stalled GET can retry after about one second. Later attempts use the configured timeout, and rate limits honor `Retry-After`.
- Logging writes to the console and an optional local file. Remove the IP and port arguments from calls to `configure_app_logging`, `BaseCore.enable_logging`, and `Helper`. Pass `overwrite_file` by keyword.
- Media loaders now raise `LoaderConfigurationError` on circular source dependencies. Multiple failed sources are still reported together in `MediaLoadErrors`.
- HTTP requests use the session cookie jar's domain and path rules. Text-cache keys distinguish same-name cookies with different scopes.
- HLS downloads limit scheduled segment tasks to the worker count. In-memory assembly also limits the number of segments waiting for an earlier segment.
- Transport retries emit one warning per replay and preserve the original traceback on terminal failure. Contextual logs preserve percent-encoded URLs.
- Remove the unused `DownloadConfigHLS.ios_support` flag. FFmpeg already applies the same remux settings to all outputs.
- In `base_api.modules.static_functions`, use `COMMON_QUALITIES` for `ALLOWED_QUALITIES`, `quality_from_variant(variant)` for `height_from_variant(variant)`, and `choose_variant(variants, target)` for `pick_by_label` and `pick_by_height`. Labels and numeric heights are both accepted as the target.
- Require Tenacity 9.2.1 or later for its supported retry-delay parameter.

# 4.3.1 — 2026-11-30

- Build the starting page URL after first-page validation so providers can use the canonical listing URL.

# 4.3.0

Release 4.3.0

Update pagination handling, validation, and documentation.

Changes since v4.2.6:

```text
README.md                    | 27 +++++++++++++++++++++++++++
 base_api/__init__.py         | 11 +++++++++++
 base_api/base.py             |  5 +++++
 base_api/modules/provider.py |  8 ++++++++
 base_api/modules/urls.py     |  4 +++-
 pyproject.toml               |  2 +-
 uv.lock                      |  2 +-
 7 files changed, 56 insertions(+), 3 deletions(-)
```

# Changelog

## 4.2.6 — 2026-11-05

- Launch FFmpeg with explicit null standard input and captured output during remuxing and metadata writing. Windows GUI launches no longer depend on an inherited console input handle.
- Keep FFmpeg subprocesses noninteractive and prevent console windows from appearing on Windows.

## 4.2.5 — 2026-10-27

- Keep URLs containing percent escapes from breaking contextual log formatting.
- Sanitize automatic download filenames and use a safe fallback when a title is missing.
- Include the resumable RAW downloader updates previously present only in the source checkout.
