# GCApp session risk scoring

Streaming risk scorer for app sessions: a model trained on labelled sessions, served by a
pipeline that replays `data/stream_sessions.csv` and writes a risk score per session.

## How to run

**Prerequisites:** Python 3.12 (built against 3.12.3), `make`, internet access (to install pinned
dependencies). Nothing else.

```bash
git clone <repo-url> && cd <repo>
make setup      # creates .venv, installs pinned requirements.txt
make run        # replays the stream through the pipeline
```

`make train` is optional - the trained artifact `models/model.joblib` is committed.

**What you should see:** <!-- TODO: paste real console output + the first lines of outputs/scored.jsonl -->

Outputs: `outputs/scored.jsonl` (`session_id`, `risk_score`, ...) and `outputs/dead_letter.jsonl`
(malformed records + reason).

Configuration (env vars, all optional): see `src/gcapp_risk/config.py`.

| Variable | Default | Meaning |
|---|---|---|
| `GCAPP_REPLAY_RATE` | `0` | records/sec, `0` = as fast as possible |
| `GCAPP_QUEUE_SIZE` | `1000` | bounded queue size |
| `GCAPP_MODEL_PATH` | `models/model.joblib` | model artifact |

Other targets: `make test`, `make clean`, `make help`.

## The model

- **Raw columns -> features, and why:** <!-- TODO: timestamp, sensor_payload, permissions, client_ua, dropped noise_* and hour_of_day -->
- **Evaluation and why:** <!-- TODO: GroupKFold by account_id, PR-AUC, recall at alert budget -->
- **Expected performance on unseen data:** <!-- TODO: a range, not a point estimate -->
- **Least confident about:** <!-- TODO: positives concentrated in ~6 accounts; synthetic data -->

## The pipeline

```
stream_sessions.csv -> producer -> bounded queue -> scorer -> outputs/scored.jsonl
                                                         \-> outputs/dead_letter.jsonl
```

- **Why this design / what I traded away / what I'd do at 100x:** <!-- TODO -->
- **Model artifact: training -> pipeline:** <!-- TODO: joblib Pipeline incl. feature step + metadata -->
- **Failure behaviour:** <!-- TODO: malformed record, model won't load, consumer falls behind -->
- **Needed before production:** <!-- TODO: monitoring, drift, auth, model registry, replay/idempotency -->

## Assumptions

<!-- TODO: anything ambiguous in the brief and the call you made -->
