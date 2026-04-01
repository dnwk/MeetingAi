import argparse
import subprocess
import sys
from typing import Optional


CUDA_INDEX_BY_TAG = {
    "cu118": "https://download.pytorch.org/whl/cu118",
    "cu121": "https://download.pytorch.org/whl/cu121",
    "cu124": "https://download.pytorch.org/whl/cu124",
}


def _run(cmd: list[str], check: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, check=check)


def _has_nvidia_smi() -> bool:
    try:
        result = _run(["nvidia-smi"])
    except FileNotFoundError:
        return False
    return result.returncode == 0


def _torch_cuda_state() -> tuple[bool, str]:
    code = (
        "import torch; "
        "print('1' if torch.cuda.is_available() else '0'); "
        "print(torch.version.cuda or '')"
    )
    result = _run([sys.executable, "-c", code])
    if result.returncode != 0:
        return False, ""

    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not lines:
        return False, ""

    available = lines[0] == "1"
    version = lines[1] if len(lines) > 1 else ""
    return available, version


def _pip_install_cuda_torch(index_url: str) -> None:
    cmd = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--upgrade",
        "--force-reinstall",
        "torch",
        "torchaudio",
        "--index-url",
        index_url,
    ]
    subprocess.run(cmd, check=True)


def _resolve_index_url(cuda_tag: str, custom_index: str) -> Optional[str]:
    if custom_index.strip():
        return custom_index.strip()
    return CUDA_INDEX_BY_TAG.get(cuda_tag.strip().lower())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check CUDA availability and install CUDA-enabled PyTorch for MeetingAi."
    )
    parser.add_argument(
        "--cuda-tag",
        default="cu124",
        help="CUDA wheel tag to install: cu118, cu121, or cu124 (default: cu124).",
    )
    parser.add_argument(
        "--index-url",
        default="",
        help="Optional custom PyTorch wheel index URL (overrides --cuda-tag).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print actions only; do not install packages.",
    )
    args = parser.parse_args()

    print(f"Python: {sys.executable}")

    if not _has_nvidia_smi():
        print("nvidia-smi not detected or failed. Skipping CUDA torch install.")
        return

    print("nvidia-smi detected.")

    already_available, cuda_version = _torch_cuda_state()
    if already_available:
        version_msg = f" (torch cuda {cuda_version})" if cuda_version else ""
        print(f"CUDA is already available in torch{version_msg}. No changes needed.")
        return

    index_url = _resolve_index_url(args.cuda_tag, args.index_url)
    if not index_url:
        raise RuntimeError(
            f"Unsupported cuda tag '{args.cuda_tag}'. Use cu118, cu121, cu124, or provide --index-url."
        )

    print(f"Installing CUDA-enabled torch from: {index_url}")
    if args.dry_run:
        print("Dry run enabled. No packages were installed.")
        return

    _pip_install_cuda_torch(index_url)

    available_after, cuda_version_after = _torch_cuda_state()
    if not available_after:
        raise RuntimeError(
            "Install completed but torch.cuda.is_available() is still False. Verify driver and wheel compatibility."
        )

    version_msg = f" (torch cuda {cuda_version_after})" if cuda_version_after else ""
    print(f"CUDA is now available in torch{version_msg}.")


if __name__ == "__main__":
    main()
