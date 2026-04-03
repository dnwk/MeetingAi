import importlib


def get_audio_device_names() -> tuple[list[str], list[str]]:
    try:
        sc = importlib.import_module("soundcard")
    except ImportError:
        return ([], [])

    microphones: list[str] = []
    speakers: list[str] = []

    try:
        for mic in sc.all_microphones(include_loopback=False):
            name = str(getattr(mic, "name", "")).strip()
            if name:
                microphones.append(name)
    except Exception:
        microphones = []

    try:
        for spk in sc.all_speakers():
            name = str(getattr(spk, "name", "")).strip()
            if name:
                speakers.append(name)
    except Exception:
        speakers = []

    # Preserve order while removing duplicates.
    microphones = list(dict.fromkeys(microphones))
    speakers = list(dict.fromkeys(speakers))
    return (microphones, speakers)
