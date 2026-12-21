# AGENTS.md

This file provides guidance to the AI agent when working with code in this repository.

## Commands

`./run.sh <video> [flags]` is the entry point on Linux. It sets `LD_LIBRARY_PATH` for the pip-installed cuDNN/cuBLAS and puts `/usr/bin` ahead of PATH so system ffmpeg wins over snap (snap ffmpeg fails on temp dirs). Running `venv/bin/python profanity_filter.py` directly loses the GPU silently. `run.bat` is the Windows equivalent.

`run.sh` hardcodes `venv/lib/python3.14/site-packages/nvidia/...` — update it if the venv's Python version changes.

No tests, no linter/formatter, no CI. Verify changes with `--dry-run` (reports detections, writes no files), optionally `-v --transcript out.txt` to inspect word timestamps.

## Safety

`process_video` modifies the input video in place (adds or replaces audio tracks). Never exercise the write path against real media without `--dry-run` first, and fix track problems through `--replace-clean` / `--cleanup` rather than by hand with ffmpeg.

## Gotchas

- Pipeline order matters: audio is extracted twice on purpose — 16 kHz mono for Whisper, then original channels for the clean track. Don't collapse it into one extraction.
- `--config` resolves against cwd, but `profanity_file` resolves against the script dir (`Path(__file__).parent`).
- `faster_whisper` and `rich` are optional imports behind try/except. Keep them optional: remote mode and plain-log fallback must work without them.
- `av` is pinned `<19` (av 19 dropped the `metadata_errors` kwarg faster-whisper still passes). Windows uses separate pinned deps in `requirements-windows.txt` and requires Python 3.11/3.12 — no 3.14 wheels.
- In `en.json`, `match` is pipe-separated and `*` means "one or more of the previous char" (`pattern_to_regex` emits `re.escape(char) + '+'`), so `fu*ck` matches `fuck` and `fuuck`.
- The TUI auto-disables when stdout isn't a tty, with `--verbose`, or `--no-tui`. Unattended runs need `-s` or `-o`, otherwise the Overwrite/Skip/Duplicate prompt blocks.

## Style

One-file script — don't split into a package. Type hints on signatures, `pathlib.Path` for paths, module logger with f-strings.

## Repo etiquette

Short commit subjects, mostly lowercase ("update reqs", "Add persistent global logging to profanity_filter.log"). Feature branches have used `claude/<slug>-<hash>`; PRs merge to `main`.
