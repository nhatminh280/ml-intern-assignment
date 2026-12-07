"""Paths and tunables. Everything is relative to the repo root and overridable via env vars."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _path(env: str, default: str) -> Path:
    p = Path(os.environ.get(env, default))
    return p if p.is_absolute() else ROOT / p


TRAIN_CSV = _path("GCAPP_TRAIN_CSV", "data/sessions_train.csv")
STREAM_CSV = _path("GCAPP_STREAM_CSV", "data/stream_sessions.csv")
MODEL_PATH = _path("GCAPP_MODEL_PATH", "models/model.joblib")
SCORED_OUT = _path("GCAPP_SCORED_OUT", "outputs/scored.jsonl")
DEAD_LETTER_OUT = _path("GCAPP_DEAD_LETTER_OUT", "outputs/dead_letter.jsonl")

# Replay speed: 0 = as fast as possible, otherwise records per second.
REPLAY_RATE = float(os.environ.get("GCAPP_REPLAY_RATE", "0"))
# Bounded queue between producer and scorer (backpressure when the scorer falls behind).
QUEUE_SIZE = int(os.environ.get("GCAPP_QUEUE_SIZE", "1000"))
# Micro-batching: score up to BATCH_SIZE records, waiting at most BATCH_WAIT_S for the batch to fill.
BATCH_SIZE = int(os.environ.get("GCAPP_BATCH_SIZE", "64"))
BATCH_WAIT_S = float(os.environ.get("GCAPP_BATCH_WAIT_S", "0.05"))
