from datetime import datetime


def render_filename(template: str, app_name: str, timestamp: datetime | None = None) -> str:
    ts = timestamp or datetime.now()
    sanitized_app = "_".join(app_name.split()).strip("_") or "unknown_app"
    tokens = {
        "app_name": sanitized_app,
        "year": f"{ts.year:04d}",
        "month": f"{ts.month:02d}",
        "day": f"{ts.day:02d}",
        "hour": f"{ts.hour:02d}",
        "minute": f"{ts.minute:02d}",
        "second": f"{ts.second:02d}",
    }
    return template.format(**tokens)
