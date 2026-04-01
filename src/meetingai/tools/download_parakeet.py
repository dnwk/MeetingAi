import argparse
import os

from meetingai.transcription.parakeet_runtime import prepare_parakeet_runtime


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pre-download a Parakeet-TDT model so first app run does not block on model download."
    )
    parser.add_argument(
        "--model",
        default="nvidia/parakeet-tdt-0.6b-v2",
        help="NeMo model name to cache locally.",
    )
    parser.add_argument(
        "--cache-dir",
        default="",
        help="Optional cache directory (sets NEMO_CACHE_DIR for this run).",
    )
    args = parser.parse_args()

    prepare_parakeet_runtime()

    if args.cache_dir.strip():
        os.environ["NEMO_CACHE_DIR"] = args.cache_dir.strip()

    try:
        from nemo.collections.asr.models import ASRModel  # type: ignore[import-not-found]
    except Exception as exc:
        raise RuntimeError(
            "NeMo ASR is required. Install with: pip install -r requirements-parakeet.txt"
        ) from exc

    print(f"Downloading/validating Parakeet model: {args.model}")
    if args.cache_dir.strip():
        print(f"Using NEMO_CACHE_DIR={os.environ['NEMO_CACHE_DIR']}")

    # from_pretrained populates local cache if not already present.
    ASRModel.from_pretrained(model_name=args.model)
    print("Parakeet model is ready in local cache.")


if __name__ == "__main__":
    main()
