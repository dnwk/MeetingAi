## Plan: Windows Tray Meeting Recorder AI

Build a new Python app in MeetingAi with a pystray-based background service that auto-starts recording when microphone usage is detected (globally or filtered to selected apps), records mic plus speaker with WASAPI, transcribes with selectable local Whisper-family models and multilingual support, then summarizes with selectable local LLM models after capture stops. Implement the architecture in this project with pluggable capture, embedded Python model runtimes, session metadata, and config persistence while keeping a tray-first UX.

**Steps**
1. Phase 1 - Architecture and project bootstrap
2. Define MeetingAi package layout for core services: tray service, monitor service, recorder service, transcription service, summarization service, session service, config service, and adapters for model backends.
3. Initialize dependency baseline and pinned versions for pystray, sounddevice/soundfile/numpy, pycaw/comtypes, faster-whisper or whisper backend(s), llama-cpp-python (for embedded summarization), tokenizer helpers, timezone/calendar utilities, and packaging tools. Depends on step 2.
4. Establish centralized logging and state machine model (Idle, Monitoring, Recording, Processing, Error, Disabled) so tray status and background workers share one source of truth. Depends on step 2.
5. Phase 2 - Audio and trigger pipeline
6. Implement microphone-usage monitor using Windows Core Audio session inspection, supporting both trigger modes: any microphone use and selected process allowlist. Depends on step 4.
7. Implement selected-app filtering with normalized process metadata and per-app debounce thresholds to avoid false starts on brief device pings. Depends on step 6.
8. Implement dual-source recorder (mic + speaker loopback) with synchronized stream buffering, mixed output generation, and clean stop semantics when mic use ends. Depends on step 6. Parallel with step 7.
9. Add robust start/stop guards (cooldown windows, minimum duration, restart backoff) to prevent rapid oscillation if mic usage flaps. Depends on steps 7 and 8.
10. Phase 3 - AI processing pipeline
11. Implement pluggable transcription engine manager with selectable local models, including multilingual options and model-level parameters in config. Depends on step 4.
12. Integrate Whisper-compatible local inference flow and post-processing output writers (full transcript, metadata JSON, optional timestamps). Depends on step 11.
13. Implement pluggable summarization engine manager for embedded local GGUF models through Python bindings (for example llama-cpp-python) with configurable prompt template, token limits, context length, and timeout/retry policy. Depends on steps 11 and 12.
14. Chain stop-event processing pipeline: finalize audio, transcribe, summarize, persist outputs, and emit tray notifications. Depends on steps 9, 12, and 13.
15. Phase 4 - Naming, storage, and UX
16. Implement naming-convention template engine supporting placeholders for app name and date/time, with per-session resolved filename preview in settings. Depends on step 4.
17. Implement session metadata store capturing trigger app, recording boundaries, model selections, processing durations, and artifact paths. Depends on steps 14 and 16.
18. Build tray UX with pystray menu actions: enable/disable monitoring, force start/stop recording, open settings, open output folder, view last status, quit. Depends on step 4.
19. Build lightweight settings UI for trigger mode, app allowlist, transcription model/language, embedded summary model path and runtime options, naming template, output folder, and retention limits. Depends on steps 11, 13, 16, and 18.
20. Phase 5 - Packaging and operations
21. Add startup behavior options (Run at login on/off) with safe registration and uninstall cleanup. Depends on step 18.
22. Package to Windows executable with embedded resources and tray icon, plus repeatable build scripts and release checklist. Depends on steps 19 and 21.
23. Add fault handling and recovery policy for model unavailable, device busy, out-of-memory, and backend timeout errors with user-visible tray alerts and persistent logs. Depends on steps 14 and 18.
24. Phase 6 - Verification and acceptance
25. Create automated tests for naming templates, state transitions, config migration/defaults, and engine-selection logic. Depends on steps 10 to 24.
26. Run manual validation matrix across Teams, Zoom, Google Meet, and browser mic prompts for both trigger modes and multilingual transcripts. Depends on steps 14 and 19.
27. Validate performance and stability for long sessions, then finalize acceptance checklist and operational guidance. Depends on steps 22, 23, 25, and 26.

**Relevant files**
- c:/Users/dnwk/Documents/MeetingAi - Project workspace root.
- c:/Users/dnwk/Documents/MeetingAi/src - Planned application package root.
- c:/Users/dnwk/Documents/MeetingAi/src/config - Planned configuration module location.
- c:/Users/dnwk/Documents/MeetingAi/src/audio - Planned audio monitoring and recording modules.
- c:/Users/dnwk/Documents/MeetingAi/src/transcription - Planned transcription engine modules.
- c:/Users/dnwk/Documents/MeetingAi/src/summary - Planned summarization engine modules.
- c:/Users/dnwk/Documents/MeetingAi/src/tray - Planned tray service and menu handlers.
- c:/Users/dnwk/Documents/MeetingAi/tests - Planned unit and integration test suite.

**Verification**
1. Unit tests: naming template resolution, placeholder sanitation, and collision handling.
2. Unit tests: state machine transitions for monitor start, trigger start, trigger stop, processing success/failure, and retries.
3. Integration tests: simulated mic-session events trigger recorder start/stop in both any-mic and selected-app modes.
4. Integration tests: end-to-end pipeline from captured audio artifact to transcript and summary artifacts with selectable models.
5. Manual test: switch language inputs (at least English plus one non-English language) and verify multilingual transcription output quality.
6. Manual test: simulate unavailable or invalid local summary model file and confirm graceful failure path still saves transcript and error details.
7. Manual test: tray-only flow (no visible main window), startup at login, and clean app exit behavior.
8. Packaging test: clean Windows machine install/run/auto-start/uninstall sequence.

**Decisions**
- Included: new project from scratch in MeetingAi.
- Included: pystray with lightweight settings window.
- Included: user-configurable trigger modes (any mic use and selected-app filtering).
- Included: selectable local transcription models with multilingual support.
- Included: embedded local summarization models through Python runtime bindings.
- Excluded from v1: direct calendar integration for meeting title resolution.

**Further Considerations**
1. Transcription backend default recommendation: faster-whisper for speed and lower memory, with optional whisper fallback for compatibility.
2. Chosen output strategy recommendation: keep raw mixed WAV plus compressed archival copy to preserve transcription quality and reduce storage.
3. Summarization backend recommendation: llama.cpp GGUF models via llama-cpp-python for fully embedded local inference without a separate service.
4. Reliability recommendation: process transcript and summary asynchronously so recording restart is never blocked by model inference.
