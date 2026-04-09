import argparse
import json
from pathlib import Path

from meetingai.config.models import AppConfig
from meetingai.services.settings_ui import edit_settings_dialog


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run MeetingAi settings dialog in isolated process")
    parser.add_argument("--input", required=True, help="Path to input config JSON")
    parser.add_argument("--output", required=True, help="Path to output config JSON")
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise FileNotFoundError(f"Input config file does not exist: {input_path}")

    with input_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    config = AppConfig.from_dict(payload)
    updated = edit_settings_dialog(config)

    if updated is None:
        return 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(updated.to_dict(), f, indent=2)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
