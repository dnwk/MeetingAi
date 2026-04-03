import copy
import importlib
import threading
import subprocess
import sys
import tkinter as tk
from tkinter import ttk
from tkinter import messagebox
import requests
import os
from typing import Callable

from meetingai.config.models import AppConfig


WHISPER_MODEL_OPTIONS = [
    "tiny",
    "base",
    "small",
    "medium",
    "large-v3",
    "large-v2",
]

PARAKEET_MODEL_OPTIONS = [
    "nvidia/parakeet-tdt-0.6b-v2",
    "nvidia/parakeet-tdt-1.1b",
]

TRANSCRIPTION_ENGINE_OPTIONS = [
    "faster_whisper",
    "parakeet_tdt",
]

LIVE_CAPTION_ENGINE_OPTIONS = [
    "faster_whisper",
    "parakeet_tdt",
]


_OLLAMA_MODELS_CACHE: dict[str, list[str]] = {}
_AUDIO_DEVICE_CACHE: tuple[list[str], list[str]] | None = None


def _get_ollama_model_names(endpoint: str) -> list[str]:
    base = endpoint.strip() or "http://localhost:11434"
    url = f"{base.rstrip('/')}/api/tags"
    try:
        response = requests.get(url, timeout=2)
        response.raise_for_status()
        payload = response.json()
        models = payload.get("models", [])
        names = [str(item.get("name", "")).strip() for item in models if item.get("name")]
        return list(dict.fromkeys([n for n in names if n]))
    except Exception:
        return []


def _get_cached_ollama_model_names(endpoint: str) -> list[str]:
    return list(_OLLAMA_MODELS_CACHE.get(endpoint.strip() or "http://localhost:11434", []))


def _set_cached_ollama_model_names(endpoint: str, models: list[str]) -> None:
    _OLLAMA_MODELS_CACHE[endpoint.strip() or "http://localhost:11434"] = list(models)


def _get_audio_device_names() -> tuple[list[str], list[str]]:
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
    global _AUDIO_DEVICE_CACHE
    _AUDIO_DEVICE_CACHE = (list(microphones), list(speakers))
    return (microphones, speakers)


def _get_cached_audio_device_names() -> tuple[list[str], list[str]]:
    if _AUDIO_DEVICE_CACHE is None:
        return ([], [])
    mics, spks = _AUDIO_DEVICE_CACHE
    return (list(mics), list(spks))


def _set_listbox_selection(listbox: tk.Listbox, values: list[str]) -> None:
    wanted = {v.strip() for v in values if v.strip()}
    for i in range(listbox.size()):
        if listbox.get(i) in wanted:
            listbox.selection_set(i)


def edit_settings_dialog(config: AppConfig) -> AppConfig | None:
    updated = copy.deepcopy(config)
    result: AppConfig | None = None

    root = tk.Tk()
    root.title("MeetingAi Settings")
    root.resizable(False, False)

    def activate_window() -> None:
        try:
            root.lift()
            root.attributes("-topmost", True)
            root.focus_force()
            root.grab_set()
            root.after(150, lambda: root.attributes("-topmost", False))
        except Exception:
            pass

    root.after(0, activate_window)

    trans_model_var = tk.StringVar(value=updated.transcription.model_name)
    live_model_var = tk.StringVar(value=updated.transcription.live_caption_model_name or updated.transcription.model_name)
    initial_engine = (updated.transcription.engine or "").strip().lower()
    if initial_engine not in TRANSCRIPTION_ENGINE_OPTIONS:
        initial_engine = "faster_whisper"
    trans_engine_var = tk.StringVar(value=initial_engine)
    live_engine_var = tk.StringVar(
        value=updated.transcription.live_caption_engine or updated.transcription.engine or "faster_whisper"
    )
    live_captions_var = tk.BooleanVar(value=updated.transcription.live_captions_enabled)
    trans_lang_var = tk.StringVar(value=updated.transcription.language)
    summary_enabled_var = tk.BooleanVar(value=updated.summary.enabled)
    summary_engine_var = tk.StringVar(value=updated.summary.engine)
    summary_endpoint_var = tk.StringVar(value=updated.summary.ollama_endpoint)
    summary_model_var = tk.StringVar(value=updated.summary.ollama_model)
    ollama_model_options = _get_cached_ollama_model_names(updated.summary.ollama_endpoint)
    if not ollama_model_options and updated.summary.ollama_model.strip():
        ollama_model_options = [updated.summary.ollama_model.strip()]
    trigger_mode_var = tk.StringVar(value=updated.trigger.mode)
    naming_template_var = tk.StringVar(value=updated.naming.template)
    output_dir_var = tk.StringVar(value=updated.recording.output_dir)
    delete_audio_after_transcription_var = tk.BooleanVar(value=updated.recording.delete_audio_after_transcription)
    capture_mic_var = tk.BooleanVar(value=updated.recording.capture_mic)
    capture_speaker_var = tk.BooleanVar(value=updated.recording.capture_speaker)
    mic_gain_var = tk.StringVar(value=str(updated.recording.mic_gain))
    speaker_gain_var = tk.StringVar(value=str(updated.recording.speaker_gain))
    microphone_devices, speaker_devices = _get_cached_audio_device_names()
    model_download_in_progress = False
    cuda_setup_in_progress = False

    notebook = ttk.Notebook(root)
    notebook.grid(row=0, column=0, padx=8, pady=8, sticky="nsew")

    transcription_tab = tk.Frame(notebook)
    summary_tab = tk.Frame(notebook)
    trigger_tab = tk.Frame(notebook)
    audio_tab = tk.Frame(notebook)
    output_tab = tk.Frame(notebook)

    notebook.add(transcription_tab, text="Transcription")
    notebook.add(summary_tab, text="Summary")
    notebook.add(trigger_tab, text="Trigger")
    notebook.add(audio_tab, text="Audio")
    notebook.add(output_tab, text="Output")

    def add_label_entry(parent: tk.Widget, label: str, var: tk.StringVar, row: int) -> int:
        tk.Label(parent, text=label, anchor="w", width=28).grid(row=row, column=0, padx=8, pady=4, sticky="w")
        tk.Entry(parent, textvariable=var, width=52).grid(row=row, column=1, padx=8, pady=4, sticky="w")
        return row + 1

    def add_label_spinbox(parent: tk.Widget, label: str, var: tk.StringVar, row: int) -> int:
        tk.Label(parent, text=label, anchor="w", width=28).grid(row=row, column=0, padx=8, pady=4, sticky="w")
        spin = ttk.Spinbox(
            parent,
            from_=0.0,
            to=20.0,
            increment=0.1,
            textvariable=var,
            width=12,
            justify="right",
        )
        spin.grid(row=row, column=1, padx=8, pady=4, sticky="w")
        return row + 1

    row_t = 0
    tk.Label(transcription_tab, text="Transcription engine", anchor="w", width=28).grid(
        row=row_t, column=0, padx=8, pady=4, sticky="w"
    )
    trans_engine_combo = ttk.Combobox(
        transcription_tab,
        textvariable=trans_engine_var,
        values=TRANSCRIPTION_ENGINE_OPTIONS,
        width=49,
        state="readonly",
    )
    trans_engine_combo.grid(row=row_t, column=1, padx=8, pady=4, sticky="w")
    row_t += 1

    tk.Label(transcription_tab, text="Transcription model", anchor="w", width=28).grid(
        row=row_t, column=0, padx=8, pady=4, sticky="w"
    )
    trans_model_combo = ttk.Combobox(
        transcription_tab,
        textvariable=trans_model_var,
        values=WHISPER_MODEL_OPTIONS,
        width=49,
        state="normal",
    )
    trans_model_combo.grid(row=row_t, column=1, padx=8, pady=4, sticky="w")
    row_t += 1

    tk.Label(transcription_tab, text="Live caption engine", anchor="w", width=28).grid(
        row=row_t, column=0, padx=8, pady=4, sticky="w"
    )
    live_engine_combo = ttk.Combobox(
        transcription_tab,
        textvariable=live_engine_var,
        values=LIVE_CAPTION_ENGINE_OPTIONS,
        width=49,
        state="readonly",
    )
    live_engine_combo.grid(row=row_t, column=1, padx=8, pady=4, sticky="w")
    row_t += 1

    tk.Label(transcription_tab, text="Live caption model", anchor="w", width=28).grid(
        row=row_t, column=0, padx=8, pady=4, sticky="w"
    )
    live_model_combo = ttk.Combobox(
        transcription_tab,
        textvariable=live_model_var,
        values=WHISPER_MODEL_OPTIONS,
        width=49,
        state="normal",
    )
    live_model_combo.grid(row=row_t, column=1, padx=8, pady=4, sticky="w")
    row_t += 1

    def _model_options_for_engine(engine: str) -> list[str]:
        norm = engine.strip().lower()
        if norm == "parakeet_tdt":
            return PARAKEET_MODEL_OPTIONS
        return WHISPER_MODEL_OPTIONS

    def refresh_transcription_model_options() -> None:
        trans_options = _model_options_for_engine(trans_engine_var.get())
        live_options = _model_options_for_engine(live_engine_var.get())

        trans_model_combo["values"] = trans_options
        live_model_combo["values"] = live_options

        if trans_model_var.get().strip() not in trans_options and trans_options:
            trans_model_var.set(trans_options[0])
        if live_model_var.get().strip() not in live_options and live_options:
            live_model_var.set(live_options[0])

    def test_model_availability() -> None:
        def _with_temp_offline_env(fn: Callable[[], None]) -> None:
            old_hf = os.environ.get("HF_HUB_OFFLINE")
            old_tf = os.environ.get("TRANSFORMERS_OFFLINE")
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            try:
                fn()
            finally:
                if old_hf is None:
                    os.environ.pop("HF_HUB_OFFLINE", None)
                else:
                    os.environ["HF_HUB_OFFLINE"] = old_hf
                if old_tf is None:
                    os.environ.pop("TRANSFORMERS_OFFLINE", None)
                else:
                    os.environ["TRANSFORMERS_OFFLINE"] = old_tf

        offline_targets = [
            ("Transcription", trans_engine_var.get().strip().lower(), trans_model_var.get().strip()),
            (
                "Live captions",
                live_engine_var.get().strip().lower(),
                live_model_var.get().strip() or trans_model_var.get().strip(),
            ),
        ]

        failures: list[str] = []
        successes: list[str] = []

        try:
            from faster_whisper import WhisperModel
        except Exception:
            WhisperModel = None  # type: ignore[assignment]

        try:
            from huggingface_hub import snapshot_download
        except Exception:
            snapshot_download = None  # type: ignore[assignment]

        def _run_test() -> None:
            for label, engine, model in offline_targets:
                if not model:
                    failures.append(f"{label}: <empty model>")
                    continue

                if engine in {"faster_whisper", "whisper"}:
                    if WhisperModel is None:
                        failures.append(f"{label}: {model} (faster-whisper unavailable)")
                        continue
                    try:
                        WhisperModel(model, local_files_only=True, compute_type="int8")
                        successes.append(f"{label}: {model}")
                    except Exception:
                        failures.append(f"{label}: {model}")
                elif engine in {"parakeet_tdt", "parakeet"}:
                    if snapshot_download is None:
                        failures.append(f"{label}: {model} (huggingface_hub unavailable)")
                        continue
                    try:
                        snapshot_download(repo_id=model, local_files_only=True)
                        successes.append(f"{label}: {model}")
                    except Exception:
                        failures.append(f"{label}: {model}")
                else:
                    failures.append(f"{label}: {model} (unsupported engine: {engine})")

        _with_temp_offline_env(_run_test)

        lines = []
        if successes:
            lines.append("Available locally:")
            lines.extend(successes)
        if failures:
            lines.append("")
            lines.append("Missing locally:")
            lines.extend(failures)

        msg = "\n".join(lines).strip() or "No models tested."
        if failures:
            messagebox.showwarning("Model Test", msg)
        else:
            messagebox.showinfo("Model Test", msg)

    model_download_status_var = tk.StringVar(value="")
    model_download_loading = ttk.Progressbar(transcription_tab, mode="indeterminate", length=220)

    def _set_model_download_ui_busy(busy: bool, status: str = "") -> None:
        model_download_status_var.set(status)
        if busy:
            model_download_loading.grid()
            model_download_loading.start(10)
        else:
            model_download_loading.stop()
            model_download_loading.grid_remove()

    def download_missing_models() -> None:
        nonlocal model_download_in_progress
        if model_download_in_progress or cuda_setup_in_progress:
            return

        targets = [
            ("Transcription", trans_engine_var.get().strip().lower(), trans_model_var.get().strip()),
            (
                "Live captions",
                live_engine_var.get().strip().lower(),
                live_model_var.get().strip() or trans_model_var.get().strip(),
            ),
        ]
        dedup_targets: list[tuple[str, str, str]] = []
        seen: set[tuple[str, str]] = set()
        for label, engine, model in targets:
            if not model:
                continue
            key = (engine, model)
            if key in seen:
                continue
            seen.add(key)
            dedup_targets.append((label, engine, model))

        if not dedup_targets:
            messagebox.showerror("Download Models", "No model selected.")
            return

        model_download_in_progress = True
        _set_model_download_ui_busy(True, "Downloading selected models...")

        def worker() -> None:
            old_hf = os.environ.get("HF_HUB_OFFLINE")
            old_tf = os.environ.get("TRANSFORMERS_OFFLINE")
            os.environ.pop("HF_HUB_OFFLINE", None)
            os.environ.pop("TRANSFORMERS_OFFLINE", None)

            downloaded: list[str] = []
            failed: list[str] = []
            try:
                from faster_whisper import WhisperModel
                from huggingface_hub import snapshot_download

                for label, engine, model in dedup_targets:
                    try:
                        if engine in {"faster_whisper", "whisper"}:
                            WhisperModel(model, local_files_only=False, compute_type="int8")
                        elif engine in {"parakeet_tdt", "parakeet"}:
                            snapshot_download(repo_id=model, local_files_only=False)
                        else:
                            raise RuntimeError(f"Unsupported engine: {engine}")
                        downloaded.append(f"{label}: {model}")
                    except Exception:
                        failed.append(f"{label}: {model}")
            except Exception:
                failed = [f"{label}: {model}" for label, _engine, model in dedup_targets]
                downloaded = []
            finally:
                if old_hf is None:
                    os.environ.pop("HF_HUB_OFFLINE", None)
                else:
                    os.environ["HF_HUB_OFFLINE"] = old_hf
                if old_tf is None:
                    os.environ.pop("TRANSFORMERS_OFFLINE", None)
                else:
                    os.environ["TRANSFORMERS_OFFLINE"] = old_tf

                def finish() -> None:
                    nonlocal model_download_in_progress
                    model_download_in_progress = False
                    _set_model_download_ui_busy(False)

                    lines = []
                    if downloaded:
                        lines.append("Downloaded:")
                        lines.extend(downloaded)
                    if failed:
                        lines.append("")
                        lines.append("Failed:")
                        lines.extend(failed)
                    message = "\n".join(lines).strip() or "No models processed."
                    model_download_status_var.set("Download complete." if downloaded and not failed else "Download finished with issues.")
                    if failed:
                        messagebox.showwarning("Download Models", message)
                    else:
                        messagebox.showinfo("Download Models", message)

                root.after(0, finish)

        threading.Thread(target=worker, daemon=True, name="settings-model-download").start()

    def configure_cuda_for_parakeet() -> None:
        nonlocal cuda_setup_in_progress
        if model_download_in_progress or cuda_setup_in_progress:
            return

        cuda_setup_in_progress = True
        _set_model_download_ui_busy(True, "Checking CUDA / installing CUDA PyTorch...")

        def worker() -> None:
            success = False
            stdout = ""
            stderr = ""
            try:
                cmd = [
                    sys.executable,
                    "-m",
                    "meetingai.tools.enable_cuda",
                    "--cuda-tag",
                    "cu124",
                ]
                result = subprocess.run(cmd, check=False, capture_output=True, text=True)
                success = result.returncode == 0
                stdout = (result.stdout or "").strip()
                stderr = (result.stderr or "").strip()
            except Exception as exc:
                stderr = str(exc)

            def finish() -> None:
                nonlocal cuda_setup_in_progress
                cuda_setup_in_progress = False
                _set_model_download_ui_busy(False)

                lines: list[str] = []
                if stdout:
                    lines.append(stdout)
                if stderr:
                    if lines:
                        lines.append("")
                    lines.append("stderr:")
                    lines.append(stderr)

                details = "\n".join(lines).strip() or "No output from CUDA setup command."
                if details:
                    print("[CUDA Setup] Begin")
                    print(details)
                    print("[CUDA Setup] End")

                if success:
                    model_download_status_var.set("CUDA check/setup completed.")
                    messagebox.showinfo("CUDA Setup", "Process completed.")
                else:
                    model_download_status_var.set("CUDA setup finished with issues.")
                    messagebox.showwarning("CUDA Setup", "Process completed with issues. Check CLI/log output.")

            root.after(0, finish)

        threading.Thread(target=worker, daemon=True, name="settings-cuda-setup").start()

    def on_engine_changed(_event: object = None) -> None:
        refresh_transcription_model_options()

    trans_engine_combo.bind("<<ComboboxSelected>>", on_engine_changed)
    live_engine_combo.bind("<<ComboboxSelected>>", on_engine_changed)
    refresh_transcription_model_options()

    model_actions = tk.Frame(transcription_tab)
    model_actions.grid(row=row_t, column=1, padx=8, pady=6, sticky="w")
    tk.Button(model_actions, text="Test Model Availability", command=test_model_availability, width=24).pack(
        side=tk.LEFT
    )
    tk.Button(model_actions, text="Download Missing Models", command=download_missing_models, width=24).pack(
        side=tk.LEFT, padx=(8, 0)
    )
    row_t += 1

    cuda_actions = tk.Frame(transcription_tab)
    cuda_actions.grid(row=row_t, column=1, padx=8, pady=(0, 6), sticky="w")
    tk.Button(
        cuda_actions,
        text="Enable CUDA For Parakeet",
        command=configure_cuda_for_parakeet,
        width=24,
    ).pack(side=tk.LEFT)
    row_t += 1

    tk.Label(transcription_tab, textvariable=model_download_status_var, anchor="w", width=52, fg="#666666").grid(
        row=row_t, column=1, padx=8, pady=(0, 2), sticky="w"
    )
    row_t += 1

    model_download_loading.grid(row=row_t, column=1, padx=8, pady=(0, 6), sticky="w")
    model_download_loading.grid_remove()
    row_t += 1

    tk.Label(transcription_tab, text="Show live captions overlay", anchor="w", width=28).grid(
        row=row_t, column=0, padx=8, pady=4, sticky="w"
    )
    tk.Checkbutton(transcription_tab, variable=live_captions_var).grid(row=row_t, column=1, padx=8, pady=4, sticky="w")
    row_t += 1

    row_t = add_label_entry(transcription_tab, "Transcription language", trans_lang_var, row_t)

    row_s = 0
    tk.Label(summary_tab, text="Generate summary", anchor="w", width=28).grid(
        row=row_s, column=0, padx=8, pady=4, sticky="w"
    )
    tk.Checkbutton(summary_tab, variable=summary_enabled_var).grid(row=row_s, column=1, padx=8, pady=4, sticky="w")
    row_s += 1

    tk.Label(summary_tab, text="Summary engine", anchor="w", width=28).grid(row=row_s, column=0, padx=8, pady=4, sticky="w")
    tk.OptionMenu(summary_tab, summary_engine_var, "ollama").grid(row=row_s, column=1, padx=8, pady=4, sticky="w")
    row_s += 1

    row_s = add_label_entry(summary_tab, "Ollama endpoint", summary_endpoint_var, row_s)

    tk.Label(summary_tab, text="Ollama model", anchor="w", width=28).grid(row=row_s, column=0, padx=8, pady=4, sticky="w")
    summary_model_combo = ttk.Combobox(
        summary_tab,
        textvariable=summary_model_var,
        values=ollama_model_options,
        width=49,
        state="normal",
    )
    summary_model_combo.grid(row=row_s, column=1, padx=8, pady=4, sticky="w")
    row_s += 1

    def refresh_ollama_models() -> None:
        endpoint = summary_endpoint_var.get().strip() or "http://localhost:11434"
        models = _get_ollama_model_names(endpoint)
        if not models:
            messagebox.showwarning("Ollama", "Could not fetch models from Ollama endpoint.")
            return
        _set_cached_ollama_model_names(endpoint, models)
        summary_model_combo["values"] = models
        if summary_model_var.get().strip() not in models:
            summary_model_var.set(models[0])

    tk.Button(summary_tab, text="Refresh Ollama Models", command=refresh_ollama_models, width=20).grid(
        row=row_s, column=1, padx=8, pady=6, sticky="w"
    )
    row_s += 1

    row_g = 0
    tk.Label(trigger_tab, text="Trigger mode", anchor="w", width=28).grid(row=row_g, column=0, padx=8, pady=4, sticky="w")
    tk.OptionMenu(trigger_tab, trigger_mode_var, "selected_apps", "specific_mic", "any_mic", "manual_only").grid(
        row=row_g, column=1, padx=8, pady=4, sticky="w"
    )
    row_g += 1

    tk.Label(trigger_tab, text="App allowlist (.exe, one per line)", anchor="w", width=28).grid(
        row=row_g, column=0, padx=8, pady=4, sticky="nw"
    )
    apps_text = tk.Text(trigger_tab, width=40, height=6)
    apps_text.grid(row=row_g, column=1, padx=8, pady=4, sticky="w")
    apps_text.insert("1.0", "\n".join(updated.trigger.selected_apps))
    row_g += 1

    tk.Label(
        trigger_tab,
        text="For specific_mic mode, monitor uses Audio tab microphone sources",
        anchor="w",
        width=52,
        fg="#666666",
    ).grid(row=row_g, column=1, padx=8, pady=(0, 4), sticky="w")
    row_g += 1

    row_o = 0
    row_o = add_label_entry(output_tab, "Naming template", naming_template_var, row_o)
    row_o = add_label_entry(output_tab, "Output folder", output_dir_var, row_o)
    tk.Label(output_tab, text="Delete audio after transcription", anchor="w", width=28).grid(
        row=row_o, column=0, padx=8, pady=4, sticky="w"
    )
    tk.Checkbutton(output_tab, variable=delete_audio_after_transcription_var).grid(
        row=row_o, column=1, padx=8, pady=4, sticky="w"
    )
    row_o += 1

    mic_list: tk.Listbox | None = None
    speaker_list: tk.Listbox | None = None
    audio_status_var = tk.StringVar(value="")
    audio_loading: ttk.Progressbar | None = None
    audio_ui_built = False
    audio_tab_refreshed = False
    refresh_in_progress = False

    def _apply_device_lists(mic_values: list[str], spk_values: list[str]) -> None:
        if mic_list is None or speaker_list is None:
            return

        selected_mics = [mic_list.get(i) for i in mic_list.curselection()]
        selected_speakers = [speaker_list.get(i) for i in speaker_list.curselection()]

        fallback_mics = [item.strip() for item in updated.recording.mic_device_hints if item.strip()]
        fallback_speakers = [item.strip() for item in updated.recording.speaker_device_hints if item.strip()]

        mic_list.delete(0, tk.END)
        speaker_list.delete(0, tk.END)
        for item in mic_values:
            mic_list.insert(tk.END, item)
        for item in spk_values:
            speaker_list.insert(tk.END, item)

        _set_listbox_selection(mic_list, selected_mics or fallback_mics)
        _set_listbox_selection(speaker_list, selected_speakers or fallback_speakers)

    def refresh_devices() -> None:
        nonlocal refresh_in_progress
        if refresh_in_progress:
            return

        refresh_in_progress = True
        audio_status_var.set("Refreshing audio devices...")
        if audio_loading is not None:
            audio_loading.grid()
            audio_loading.start(10)

        def worker() -> None:
            mic_values, spk_values = _get_audio_device_names()

            def apply_lists() -> None:
                nonlocal refresh_in_progress
                _apply_device_lists(mic_values, spk_values)
                refresh_in_progress = False
                audio_status_var.set("")
                if audio_loading is not None:
                    audio_loading.stop()
                    audio_loading.grid_remove()

            root.after(0, apply_lists)

        threading.Thread(target=worker, daemon=True, name="settings-audio-refresh").start()

    def build_audio_tab_once() -> None:
        nonlocal audio_ui_built, mic_list, speaker_list, audio_loading
        if audio_ui_built:
            return

        row_a = 0
        tk.Label(audio_tab, text="Capture microphone", anchor="w", width=28).grid(row=row_a, column=0, padx=8, pady=4, sticky="w")
        tk.Checkbutton(audio_tab, variable=capture_mic_var).grid(row=row_a, column=1, padx=8, pady=4, sticky="w")
        row_a += 1

        tk.Label(audio_tab, text="Capture speaker output", anchor="w", width=28).grid(row=row_a, column=0, padx=8, pady=4, sticky="w")
        tk.Checkbutton(audio_tab, variable=capture_speaker_var).grid(row=row_a, column=1, padx=8, pady=4, sticky="w")
        row_a += 1

        row_a = add_label_spinbox(audio_tab, "Mic gain", mic_gain_var, row_a)
        row_a = add_label_spinbox(audio_tab, "Speaker gain", speaker_gain_var, row_a)

        audio_status_label = tk.Label(audio_tab, textvariable=audio_status_var, anchor="w", width=52, fg="#666666")
        audio_status_label.grid(row=row_a, column=1, padx=8, pady=(0, 2), sticky="w")
        row_a += 1

        audio_loading = ttk.Progressbar(audio_tab, mode="indeterminate", length=220)
        audio_loading.grid(row=row_a, column=1, padx=8, pady=(0, 6), sticky="w")
        audio_loading.grid_remove()
        row_a += 1

        tk.Label(audio_tab, text="Microphone sources", anchor="w", width=28).grid(row=row_a, column=0, padx=8, pady=4, sticky="nw")
        mic_list = tk.Listbox(audio_tab, selectmode=tk.MULTIPLE, width=50, height=6, exportselection=False)
        mic_list.grid(row=row_a, column=1, padx=8, pady=4, sticky="w")
        for item in microphone_devices:
            mic_list.insert(tk.END, item)
        _set_listbox_selection(mic_list, updated.recording.mic_device_hints)
        row_a += 1

        tk.Label(audio_tab, text="Speaker output sources", anchor="w", width=28).grid(row=row_a, column=0, padx=8, pady=4, sticky="nw")
        speaker_list = tk.Listbox(audio_tab, selectmode=tk.MULTIPLE, width=50, height=6, exportselection=False)
        speaker_list.grid(row=row_a, column=1, padx=8, pady=4, sticky="w")
        for item in speaker_devices:
            speaker_list.insert(tk.END, item)
        _set_listbox_selection(speaker_list, updated.recording.speaker_device_hints)
        row_a += 1

        tk.Button(audio_tab, text="Refresh Device List", command=refresh_devices, width=20).grid(
            row=row_a, column=1, padx=8, pady=6, sticky="w"
        )

        audio_ui_built = True

    def on_tab_changed(_event: object = None) -> None:
        nonlocal audio_tab_refreshed
        if audio_tab_refreshed:
            return
        selected_tab = notebook.select()
        try:
            tab_text = str(notebook.tab(selected_tab, "text"))
        except Exception:
            tab_text = ""
        if tab_text == "Audio":
            build_audio_tab_once()
            audio_tab_refreshed = True
            # Defer refresh so tab switch remains instant/responsive.
            root.after(10, refresh_devices)

    notebook.bind("<<NotebookTabChanged>>", on_tab_changed)

    def on_save() -> None:
        nonlocal result
        apps_raw = apps_text.get("1.0", "end").splitlines()
        selected_apps = [item.strip().lower() for item in apps_raw if item.strip()]
        if mic_list is not None:
            selected_mics = [mic_list.get(i) for i in mic_list.curselection()]
        else:
            selected_mics = [item.strip() for item in updated.recording.mic_device_hints if item.strip()]

        if speaker_list is not None:
            selected_speakers = [speaker_list.get(i) for i in speaker_list.curselection()]
        else:
            selected_speakers = [item.strip() for item in updated.recording.speaker_device_hints if item.strip()]

        if trigger_mode_var.get().strip().lower() == "selected_apps" and not selected_apps:
            messagebox.showerror("Validation", "Provide at least one app in allowlist for selected_apps mode.")
            return

        if not capture_mic_var.get() and not capture_speaker_var.get():
            messagebox.showerror("Validation", "Enable at least one capture source: microphone or speaker output.")
            return

        updated.transcription.engine = trans_engine_var.get().strip().lower() or "faster_whisper"
        updated.transcription.live_caption_engine = (
            live_engine_var.get().strip().lower() or updated.transcription.engine
        )
        updated.transcription.model_name = trans_model_var.get().strip() or updated.transcription.model_name
        updated.transcription.live_caption_model_name = (
            live_model_var.get().strip() or updated.transcription.model_name
        )
        # Transcription is local-only by product requirement.
        updated.transcription.local_model_path = ""
        updated.transcription.local_files_only = True
        updated.transcription.live_captions_enabled = bool(live_captions_var.get())
        updated.transcription.language = trans_lang_var.get().strip() or "auto"

        updated.summary.enabled = bool(summary_enabled_var.get())
        updated.summary.engine = summary_engine_var.get().strip().lower() or "ollama"
        updated.summary.ollama_endpoint = summary_endpoint_var.get().strip() or "http://localhost:11434"
        updated.summary.ollama_model = summary_model_var.get().strip() or "llama3.2:3b"

        updated.trigger.mode = trigger_mode_var.get().strip().lower() or "selected_apps"
        updated.trigger.selected_apps = selected_apps
        updated.trigger.selected_mic_devices = [item.strip() for item in selected_mics if item.strip()]

        updated.naming.template = naming_template_var.get().strip() or updated.naming.template
        updated.recording.output_dir = output_dir_var.get().strip() or updated.recording.output_dir
        updated.recording.delete_audio_after_transcription = bool(delete_audio_after_transcription_var.get())
        updated.recording.capture_mic = bool(capture_mic_var.get())
        updated.recording.capture_speaker = bool(capture_speaker_var.get())
        updated.recording.mic_device_hints = [item.strip() for item in selected_mics if item.strip()]
        updated.recording.speaker_device_hints = [item.strip() for item in selected_speakers if item.strip()]

        try:
            updated.recording.mic_gain = max(0.0, float(mic_gain_var.get().strip() or updated.recording.mic_gain))
            updated.recording.speaker_gain = max(
                0.0, float(speaker_gain_var.get().strip() or updated.recording.speaker_gain)
            )
        except ValueError:
            messagebox.showerror("Validation", "Mic gain and Speaker gain must be numeric values.")
            return

        result = updated
        try:
            if root.grab_current() == root:
                root.grab_release()
        except Exception:
            pass
        root.destroy()

    def on_cancel() -> None:
        try:
            if root.grab_current() == root:
                root.grab_release()
        except Exception:
            pass
        root.destroy()

    button_frame = tk.Frame(root)
    button_frame.grid(row=1, column=0, pady=(0, 10))
    tk.Button(button_frame, text="Save", width=12, command=on_save).pack(side=tk.LEFT, padx=6)
    tk.Button(button_frame, text="Cancel", width=12, command=on_cancel).pack(side=tk.LEFT, padx=6)

    root.mainloop()
    return result
