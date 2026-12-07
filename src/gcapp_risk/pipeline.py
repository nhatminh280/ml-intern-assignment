"""Streaming pipeline: `python -m gcapp_risk.pipeline` (or `make run`).

    stream_sessions.csv --> producer --> bounded queue --> scorer --> outputs/scored.jsonl
                                                              \\--> outputs/dead_letter.jsonl

Design notes to keep (for README / interview):
  * Read the CSV row by row with csv.DictReader. Do NOT use pandas defaults: pd.read_csv silently
    turns "N/A" into NaN, so a malformed record would never be seen or logged.
  * Known bad records in the stream: empty event_ts, truncated JSON payload,
    handshake_ms="N/A", retry_count="-".
  * Catch exceptions PER RECORD, send the record + reason to the dead-letter file, keep going.
  * Load the model once at startup; if it cannot be loaded, fail fast with a clear message.
  * Bounded queue = backpressure when the scorer is slower than the producer.
  * Scoring row-by-row with pandas is slow - consider micro-batches and explain the trade-off.
"""
from __future__ import annotations

from . import config


def load_model():
    """Load config.MODEL_PATH; raise a clear error (and exit non-zero) if missing/incompatible."""
    raise NotImplementedError


def produce(queue) -> None:
    """Replay config.STREAM_CSV into the queue (respect config.REPLAY_RATE)."""
    raise NotImplementedError


def score_loop(queue, model) -> None:
    """Consume, validate/parse, score, write. Never let one bad record stop the loop."""
    raise NotImplementedError


def main() -> None:
    # TODO: load model -> start producer + scorer -> print summary (processed / scored / rejected)
    raise NotImplementedError


if __name__ == "__main__":
    main()
