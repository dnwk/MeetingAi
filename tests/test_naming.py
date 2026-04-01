from datetime import datetime

from meetingai.services.naming import render_filename


def test_render_filename_replaces_tokens() -> None:
    result = render_filename(
        "{app_name}_{year}{month}{day}_{hour}{minute}{second}",
        "Microsoft Teams",
        timestamp=datetime(2026, 3, 31, 9, 5, 7),
    )

    assert result == "Microsoft_Teams_20260331_090507"
