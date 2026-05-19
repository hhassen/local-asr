"""
state.py — persist progress so the pipeline can be paused and resumed

Checkpoint file lives next to the audio file:
  /path/to/audio.mp3  →  /path/to/audio.checkpoint.json

Schema:
{
  "done":      [0, 1, 2, ...],   // chunk indices already processed
  "language":  "english",        // detected on chunk 0, reused from chunk 1+
  "srt_index": 42                // next subtitle number (for correct SRT continuity)
}
"""

import json
from pathlib import Path


class CheckpointStore:
    def __init__(self, audio_path: str):
        self.path  = Path(audio_path).with_suffix(".checkpoint.json")
        self.state = self._load()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load(self) -> dict:
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text())
                print(f"[checkpoint] resuming from {self.path.name} "
                      f"(chunks done: {len(data.get('done', []))})")
                return data
            except (json.JSONDecodeError, KeyError):
                print("[checkpoint] corrupt file — starting fresh")
        return {"done": [], "language": None, "srt_index": 1}

    def save(self):
        self.path.write_text(json.dumps(self.state, indent=2))

    def delete(self):
        """Remove the checkpoint after a successful full run."""
        if self.path.exists():
            self.path.unlink()

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def is_done(self, chunk_idx: int) -> bool:
        return chunk_idx in self.state["done"]

    @property
    def resume_chunk(self) -> int:
        done = self.state["done"]
        return max(done) + 1 if done else 0

    @property
    def language(self) -> str | None:
        return self.state["language"]

    @property
    def srt_index(self) -> int:
        return self.state["srt_index"]

    # ------------------------------------------------------------------
    # Updates (always flush to disk immediately)
    # ------------------------------------------------------------------

    def mark_done(self, chunk_idx: int, language: str | None, srt_index: int):
        self.state["done"].append(chunk_idx)
        self.state["srt_index"] = srt_index
        if language and not self.state["language"]:
            self.state["language"] = language
        self.save()