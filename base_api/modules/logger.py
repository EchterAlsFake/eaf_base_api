import os
import logging
from contextlib import contextmanager
from contextvars import ContextVar


# ContextVars keep concurrent media operations separate, including to_thread work.
_operation: ContextVar[tuple[str | None, str | None]] = ContextVar("eaf_log_operation", default=(None, None))


def class_name(owner: object) -> str:
    cls = owner if isinstance(owner, type) else type(owner)
    return f"{cls.__module__}.{cls.__qualname__}"


@contextmanager
def log_context(owner: object | None = None, url: str | None = None):
    current_class, current_url = _operation.get()
    token = _operation.set((class_name(owner) if owner is not None else current_class,
                            url if url is not None else current_url))
    try:
        yield
    finally:
        _operation.reset(token)


class ContextLogger(logging.LoggerAdapter):
    """Include the API class and URL even with an application's own formatter."""

    def log(self, level, msg, *args, **kwargs):
        if not self.isEnabledFor(level):
            return
        active_class, active_url = _operation.get()
        context = {"class_name": active_class or self.extra.get("class_name", "-"),
                   "url": active_url or "-"}
        context.update(kwargs.get("extra") or {})
        kwargs["extra"] = context
        prefix = f"[class={context['class_name']} url={context['url']}]"
        if args:
            prefix = prefix.replace("%", "%%")
        kwargs["stacklevel"] = kwargs.get("stacklevel", 1) + 1
        self.logger.log(level, f"{prefix} {msg}", *args, **kwargs)


def get_logger(name: str, owner: object | None = None) -> ContextLogger:
    """Get a library logger without changing handlers or application log levels."""
    return ContextLogger(logging.getLogger(name),
                         {"class_name": class_name(owner) if owner is not None else "-"})

def is_android() -> bool:
    return "ANDROID_ROOT" in os.environ and "ANDROID_DATA" in os.environ

def get_log_file_path(filename: str = "app.log") -> str:
    if is_android():
        return os.path.join(os.environ.get("HOME", ""), filename)
    return filename


def configure_app_logging(
    logger_name: str | None = None,
    log_file: str | None = None,
    level: int = logging.INFO,
    *,
    overwrite_file: bool = False
) -> logging.Logger:
    """
    Configure console logging and an optional local log file at application startup.
    """
    # If logger_name is None, it configures the Root Logger (captures everything)
    logger = logging.getLogger(logger_name)
    logger.setLevel(level)

    format_ = "%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d %(funcName)s - %(message)s"
    formatter = logging.Formatter(format_)

    # Avoid duplicating handlers if this is called twice
    existing_handler_types = [type(h) for h in logger.handlers]

    if logging.StreamHandler not in existing_handler_types:
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)

    if log_file and logging.FileHandler not in existing_handler_types:
        log_file = get_log_file_path(log_file)
        file_mode = 'w' if overwrite_file else 'a'
        fh = logging.FileHandler(log_file, mode=file_mode)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger
