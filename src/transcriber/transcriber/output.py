"""
output.py — incremental writers for SRT, TXT, and JSON-Lines

Each format is opened in append mode on every chunk so that:
  - Output files are valid and readable at any point during processing.
  - Pausing (Ctrl+C) leaves behind a partial but correct transcript.
  - Resuming simply appends more content without touching existing lines.

Formats produced:
  <base>.srt    — SubRip subtitles (one entry per segment)
  <base>.vtt    — WebVTT (same content, different header/format)
  <base>.txt    — Plain text, space-joined words
  <base>.jsonl  — JSON-Lines: one JSON object per segment
  <base>.json   — Pretty-printed JSON: one JSON object per segment
"""

import json
from pathlib import Path


def _srt_timestamp(seconds: float) -> str:
    h, rem = divmod(int(seconds), 3600)
    m, s   = divmod(rem, 60)
    ms     = int((seconds % 1) * 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def _vtt_timestamp(seconds: float) -> str:
    # VTT uses a dot instead of a comma
    return _srt_timestamp(seconds).replace(",", ".")


class IncrementalWriter:
    """
    Flush one chunk's worth of segments to all output files immediately.

    Usage:
        writer = IncrementalWriter("/path/to/audio.mp3", start_index=1)
        writer.append_chunk(segments, language="english")
        # writer.index is updated after each call
    """

    def __init__(self, audio_path: str, start_index: int = 1):
        base        = Path(audio_path).with_suffix("")
        self.srt    = base.with_suffix(".srt")
        self.vtt    = base.with_suffix(".vtt")
        self.txt    = base.with_suffix(".txt")
        self.jsonl  = base.with_suffix(".jsonl")
        self.index  = start_index

        # Write VTT header once (only if the file is new / empty)
        if not self.vtt.exists() or self.vtt.stat().st_size == 0:
            self.vtt.write_text("WEBVTT\n\n")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def append_chunk(self, segments: list[dict], language: str | None):
        """Write segments to all four output files atomically per format."""
        if not segments:
            return
        self._write_srt(segments)
        self._write_vtt(segments)
        self._write_txt(segments)
        self._write_jsonl(segments, language)

    # ------------------------------------------------------------------
    # Format writers
    # ------------------------------------------------------------------

    def _write_srt(self, segments: list[dict]):
        with open(self.srt, "a", encoding="utf-8") as f:
            for seg in segments:
                f.write(f"{self.index}\n")
                f.write(f"{_srt_timestamp(seg['start'])} --> {_srt_timestamp(seg['end'])}\n")
                f.write(f"{seg['word']}\n\n")
                self.index += 1

    def _write_vtt(self, segments: list[dict]):
        with open(self.vtt, "a", encoding="utf-8") as f:
            for seg in segments:
                f.write(f"{_vtt_timestamp(seg['start'])} --> {_vtt_timestamp(seg['end'])}\n")
                f.write(f"{seg['word']}\n\n")

    def _write_txt(self, segments: list[dict]):
        with open(self.txt, "a", encoding="utf-8") as f:
            f.write(" ".join(s["word"] for s in segments) + " ")

    def _write_jsonl(self, segments: list[dict], language: str | None):
        with open(self.jsonl, "a", encoding="utf-8") as f:
            for seg in segments:
                obj = {"word": seg["word"], "start": seg["start"],
                       "end": seg["end"], "language": language}
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def jsonl_to_json(jsonl_path: str) -> str:
    """
    Convert a completed .jsonl file to a single pretty-printed .json file.
    Returns the path of the written JSON file.
    """
    src  = Path(jsonl_path)
    dst  = src.with_suffix(".json")
    rows = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    dst.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    return str(dst)