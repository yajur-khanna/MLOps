# Lab 5: monitoring an ML job with the ELK stack

Based on the course's [ELK Docker lab](https://github.com/raminmohammadi/MLOps/tree/main/Labs/ELK_Labs/ELK_Docker). In the original, a model retrains on Iris every 2 minutes and a script "detects drift" in synthetic data. Logstash ships the logs to Elasticsearch, Kibana shows them, and Metricbeat watches the stack.

This version uses **its own example and its own data**. A model forecasts hourly bike-share demand in Washington DC, and it runs **week by week through 2012**. Each week it is scored against the real counts, and three things are **measured**:
- its error
- the completeness of the data
- the drift in its inputs

When its error stays too high, it **retrains itself**. Every step is logged as structured JSON, and Logstash, Elasticsearch and Kibana turn those logs into searchable, chartable data. The original lab is kept unchanged in [`reference/`](reference/).

## The data

[Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset), UCI Machine Learning Repository, licensed CC BY 4.0. It records the hourly rentals of Capital Bikeshare from 1 January 2011 to 31 December 2012: 17,379 hours, with the calendar and the weather.

Citation: Fanaee-T, H. and Gama, J. (2013). *Event labeling combining ensemble detectors and background knowledge*. Progress in Artificial Intelligence, 1-15. https://doi.org/10.1007/s13748-013-0040-3

`ml/data/hour.csv` is the UCI file and `ml/data/UCI_Readme.txt` is UCI's description, both unchanged except that Git stores their Windows line endings as Unix ones. The model predicts `cnt`, the rentals in one hour, from 11 features:
- the season, month, hour and weekday
- whether it is a holiday or a working day
- the weather type, temperature, feels-like temperature, humidity and wind speed

`casual` and `registered` add up to `cnt`, so they are never used as features. The year is left out on purpose: the model doesn't know which year it is.

The data has two properties that make it a good monitoring case. The original lab's data had neither.
- **Demand grew.** The mean hourly rentals in 2012 were 1.4 to 2.5 times those of the same month in 2011. A model trained on 2011 really does degrade.
- **The data has an incident.** On 29 and 30 October 2012, when Hurricane Sandy reached Washington, the data has 1 and 11 recorded hours.

## What is different from the original lab

| | Original lab | This lab |
|---|---|---|
| Data | Iris (built into scikit-learn) and `make_classification`. `Air_Quality.csv` is shipped but never used | Real hourly bike-share data with a real change over time |
| Task | Classification, retrained every 2 minutes on the same data with random noise added | Regression, trained on 2011, then run on 2012 one week at a time |
| Hyperparameters | Drawn at random, including combinations scikit-learn refuses (`penalty="none"`, or elasticnet without `l1_ratio`), so some runs crash | A small valid grid, scored on a time-based hold-out; every candidate is logged; a naive baseline to beat |
| "Drift detection" | Plants drift in 5% of each batch, then logs "drift detected". Nothing is measured | The **PSI** of 7 columns against the same month of the training window, plus missing hours and the error against real counts |
| Response to drift | None | **Automatic retraining** after 3 weeks of degraded error, weighted toward recent weeks. Feature drift alone never retrains |
| Log format | Plain text, read by Logstash with a **JSON codec**, so every line fails to parse | One JSON object per line, with numbers kept as numbers |
| Logstash filter | Four grok patterns; most lines fail them, and the false-positive and false-negative rates (logged as arrays) never match | No grok needed; a `date` filter; one index per stream |
| Kibana's time axis | When Logstash read the line | When the event happened (the scored week) |
| Restart of Logstash | `sincedb_path => "/dev/null"`, so every event is indexed again: duplicates | File positions kept on a volume, **and** the event id is the document id: no duplicates |
| A line that is not JSON | Mixed in with the good events | Sent to its own index, `ml-unparsed` |
| Elastic version | 7.16.2 | 9.5.7, the same for every image |
| Start order | `depends_on`: waits for a container to *start* | Health checks: waits until Elasticsearch and Kibana *answer* |
| Kibana | `ELASTICSEARCH_URL` (a 6.x setting), an encryption key hard-coded in the compose file, data views made by hand | `ELASTICSEARCH_HOSTS`, no key in the repo, data views created by a setup step |
| Ports | 9200, 9300, 9600 and 5601 open on every interface, with security off | Bound to `127.0.0.1` only |
| Memory | Heaps set, no container limits | A heap and a memory limit per container, both measured |
| Metricbeat | Every container on the machine | Only this lab's containers, and optional (`--profile monitoring`) |
| Filebeat | `filebeat.yml` present but not in the compose file, and pointing at TLS certificates that do not exist | Removed: Logstash reads the files itself |
| Where Python runs | On your machine, with whatever packages you have | Its own container, with pinned versions |
| Tests | None | 38 tests |

## How it works

```
 ml container                       Logstash                        Elasticsearch            Kibana
 ─────────────                      ────────                        ─────────────            ──────
 pipeline.py                        file input (tail)               ml-training              data views,
  ├─ validate the data              json codec                      ml-monitoring            Discover,
  ├─ train v1 on 2011        ──►    date: event_time -> @timestamp  ml-unparsed       ──►    dashboards
  └─ each week of 2012:      logs/  route by "stream"
       score, check, PSI,           document_id = event_id
       alert, retrain?                                                   ▲
                                                                         │ report.py reads it back -> outputs/*.png
```

1. `ml/src/pipeline.py` validates the data against 10 rules, trains the first model and runs 2012 week by week. Each scored week writes a `batch_scored` event with:
   - its error (MAE, RMSE, bias, and the ratio to the model's own hold-out MAE)
   - its missing hours
   - the PSI of each watched column

   Alerts are `alert` events (`performance_degraded`, `feature_drift`, `data_quality`). A retrain writes `retrain_triggered`, and then its own training events.
2. Logstash tails `logs/*.log`. It parses each line as JSON and sets `@timestamp` to the event's own time, then writes the event to `ml-training` or `ml-monitoring` with its `event_id` as the document id.
3. Kibana gets three data views from `kibana/create_data_views.sh`.
4. `ml/src/report.py` queries Elasticsearch, never the files, and draws the charts below.

## Files

| Path | What it is |
|---|---|
| `docker-compose.yml` | The stack: Elasticsearch, Logstash, Kibana, the Kibana setup step, the ML job, the report and Metricbeat |
| `ml/src/jsonlog.py` | JSON-lines logging (built on Lab 1's logging): an event id, an event type, the event time, typed fields; NaN becomes null |
| `ml/src/data.py` | Loading, the 10 validation rules, weekly batches |
| `ml/src/drift.py` | The PSI and its severity bands |
| `ml/src/model.py` | The grid search on a time-based hold-out, the naive baseline, recency weights, saving with a SHA-256 |
| `ml/src/pipeline.py` | Training, weekly scoring, alerts and the retraining policy |
| `ml/src/compare_policies.py` | Runs 2012 three times (weighted, uniform, never), quietly |
| `ml/src/report.py` | Reads the indices back and draws `outputs/*.png` |
| `ml/tests/test_ml_job.py` | 38 tests |
| `logstash/pipeline/ml-logs.conf`, `logstash/config/logstash.yml` | The Logstash pipeline and settings |
| `kibana/create_data_views.sh` | Creates the data views through Kibana's API |
| `metricbeat/metricbeat.yml` | Stack monitoring, and this lab's containers only |
| `outputs/` | The results of the run below |
| `reference/` | The original lab |

## Run it

From this folder, with Docker running and about **4 GB of memory given to Docker**. These are the measured amounts: Elasticsearch 0.65 GB, Logstash 0.5 GB, Kibana 0.9 GB. Use `docker-compose` instead of `docker compose` if that is what your Docker has.

```bash
docker compose up -d --build                       # the stack, the data views and the ML job
docker compose logs -f ml                          # watch the job: about a minute (1 s per scored week)
open http://localhost:5601                         # Kibana: Discover > "ML monitoring: scored weeks, drift and alerts"

docker compose --profile report run --rm report    # charts read back from Elasticsearch, into outputs/
docker compose run --rm ml python src/compare_policies.py   # the three retraining policies side by side
docker compose run --rm ml python -m pytest -q     # the tests

docker compose --profile monitoring up -d          # optional: Metricbeat
docker compose down -v                             # stop everything and delete the indices
```

In Kibana, set the time picker to **1 January 2012 to 1 January 2013**, because the events carry their 2012 business time.

| Setting | Default | What it does |
|---|---|---|
| `RETRAIN_POLICY` | `weighted` | `weighted`, `uniform` or `never` |
| `SLEEP_SECONDS` | `1` | The pause after each scored week, so the dashboard fills live; `0` runs straight through |
| `MAE_RATIO_LIMIT`, `CONSECUTIVE` | `1.5`, `3` | Degraded means a week's MAE is above 1.5 times the model's hold-out MAE; 3 degraded weeks in a row trigger a retrain |
| `HALF_LIFE_DAYS`, `WINDOW_DAYS` | `28`, `365` | A retrain uses the last 365 days, and a row's weight halves every 28 days of age |
| `MISSING_LIMIT`, `MIN_DRIFT_ROWS` | `0.05`, `72` | Above 5% of hours missing is a data-quality alert; under 72 rows, no PSI is computed |
| `ES_HEAP`, `LS_HEAP`, `KIBANA_HEAP_MB` | `256m`, `256m`, `768` | The heaps. Kibana 9.5 ran out of heap at 512 and went past its 1.5 GB limit at 1024 |

## Results

Measured on 2026-11-30. The numbers are in `outputs/run_summary.json`, `outputs/policy_comparison.json` and `outputs/es_summary.json`.

**The first model** (trained January to October 2011, held out on November and December): MAE **32.56** rentals per hour, against **41.37** for the naive baseline (the mean of the same hour on the same kind of day).

**2012 with the weighted policy:**
- 53 weeks scored.
- 15 weeks were degraded, which triggered 4 retrains (model v5 at the end).
- The 2012 MAE was **75.48**.
- The Sandy week raised the only data-quality alert: 36 of 168 hours were missing.

![Weekly MAE in 2012, with the degraded line and the retrains](outputs/mae_by_week.png)

**Which retraining policy.** The same data, the same first model and the same trigger were used for each, so only the policy differs:

| Policy | 2012 MAE | Retrains | Degraded weeks |
|---|---|---|---|
| **weighted** (last 365 days, recent weeks weigh more) | **75.48** | 4 | 15 |
| uniform (last 365 days, equal weights) | 85.07 | 5 | 19 |
| never | 89.71 | 0 | 52 of 53 |

Weighting by recency lowers the error by 16% against never retraining. Equal weights barely help: most of a 365-day window is 2011, so the model keeps learning the old level of demand.

**What the drift numbers show.** This is the main lesson of the lab:

![PSI per week for each watched column](outputs/psi_by_week.png)

- **Demand itself drifted** (`cnt`, with PSI above 0.25 in 81% of the weeks). That is the change that breaks the model. Without retraining, the 2011 model under-predicts every one of the 12 months of 2012, by 54 to 111 rentals an hour. Even with weighted retraining, 45 of the 52 weeks are still under-predicted.
- **The weather "drifted" too:** temperature and humidity are above 0.25 in 81% and 71% of the weeks, for 153 feature-drift alerts in all. Part of it is real: January 2012 was warmer than January 2011, with a scaled mean temperature of 0.275 against 0.197. Part comes from comparing one week with a whole month. But the model was trained on a full year of weather, so a warm January week does not hurt it.
- **Hour of day and working day stay near 0**, as they should.

That is why retraining here is driven by **measured error, not by feature drift**. Retraining on every feature-drift alert would have retrained almost every week without fixing anything.

![Alerts per type](outputs/alerts.png)

**What reached Elasticsearch.** All 258 log lines were indexed:

| Index | Documents |
|---|---|
| `ml-training` | 31 |
| `ml-monitoring` | 227 |
| `ml-unparsed` | 0 (there were no bad lines) |

The fields are typed as follows. Without types, Kibana could not chart them.

| Fields | Type |
|---|---|
| `@timestamp`, `event_time` | `date` |
| `mae`, `mae_ratio`, `missing_share`, each `psi.*` | `float` |
| `model_version` | `long` |

**An honest weakness.** The first retrained model, v2, only matched the naive baseline on its own 4-week hold-out (50.94 against 50.64), because that hold-out falls on the jump in demand. The later models beat the baseline clearly (v3 60.77 against 79.16, v4 63.41 against 109.5).

## Using it in Kibana

Open Discover with the **ML monitoring** data view and the 2012 time range.

| Question | Query (KQL) |
|---|---|
| Every scored week | `event_type : "batch_scored"` |
| Degraded weeks | `event_type : "batch_scored" and performance_status : "degraded"` |
| The retrains | `event_type : "retrain_triggered"` |
| Temperature drift alerts | `alert_type : "feature_drift" and feature : "temp"` |
| The Sandy week | `alert_type : "data_quality"` |
| Everything that needs attention | `tags : "needs_attention"` |

To build a dashboard (Dashboards > Create > Lens):
1. **Weekly MAE:** a line chart, with `@timestamp` (weekly) on the x-axis and the average of `mae` on the y-axis. Filter on `event_type : "batch_scored"` and break it down by `model_version`.
2. **Drift:** a line chart of the average of `psi.temp`, `psi.hum` and `psi.cnt` per week.
3. **Alerts:** a bar chart of the count of records by `alert_type.keyword`.
4. **Training:** on the **ML training** data view, a table of `model_version`, `holdout_mae` and `baseline_mae` for `event_type : "training_completed"`.

## How it was tested

- **The 38 tests** pass in the container. They cover:
  - JSON logging: numbers stay numbers, NaN becomes null, reserved names are refused, each event gets its own id
  - each validation rule
  - weekly batches covering every hour exactly once
  - the Sandy week
  - the PSI on equal, shifted and categorical data
  - recency weights
  - a short end-to-end run
  - the one-day week getting no PSI
- **On a Mac with 2 GB of Docker memory** (Colima), every part ran, one stage at a time:
  - **The ML job** wrote 258 JSON lines.
  - **Elasticsearch and Logstash:**
    - all 258 were indexed, with `@timestamp` set to the 2012 week
    - there were no parse or date failures
    - every warning event was tagged `needs_attention` (178 of 178 on the first run; the final run has 173)
  - **A non-JSON line** went to `ml-unparsed`.
  - **Deleting Logstash's file positions** made it read everything again. Elasticsearch received 464 writes to `ml-monitoring` and still held exactly 232 documents: no duplicates.
  - **Kibana with the setup step:**
    - three data views were created
    - Kibana saw 119 fields with the right types
    - it started cleanly twice in a row at the default heap of 768 MB
  - **The report** read everything back.
  - **Metricbeat:**
    - stack monitoring of Elasticsearch and Logstash worked
    - Docker metrics were recorded for this lab's containers only
    - a container from outside the lab, running at the same time, was not recorded
- **Not verified:**
  - All services running at once. 2 GB of Docker memory is less than they need together, so each stage was run separately.
  - Kibana's screens in a browser. Kibana was checked through its API only.
  - Linux permissions on the mounted folders.

## Security

This is a local lab, not a deployment. Elasticsearch security is off: there is no login and no TLS. Every port is bound to `127.0.0.1`, so nothing is reachable from your network. Anything beyond your own machine would need `xpack.security.enabled: true` with passwords and TLS, a Kibana encryption key from a secret store, and the Logstash output configured with credentials.

## Troubleshooting

- **Kibana exits with 134 or 137:** it is out of memory. 134 means its heap ran out, so raise `KIBANA_HEAP_MB`. 137 means it went past its container limit, so give Docker more memory.
- **Metricbeat records no container metrics:** it needs the Docker socket at `/var/run/docker.sock` inside Docker's VM. That works with Docker Desktop and with Colima.
- **Kibana shows nothing:** set the time range to 2012. The events carry their business time, not today's date.
