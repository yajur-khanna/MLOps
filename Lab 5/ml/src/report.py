"""Read the monitoring events back from Elasticsearch and draw them: proof that what Logstash indexed is typed,
queryable data, not just text.

    python src/report.py        # ES_URL defaults to http://elasticsearch:9200; charts go to OUTPUT_DIR

It queries the indices Logstash writes (ml-monitoring, ml-training), never the log files, and saves:
  mae_by_week.png      weekly MAE, the degraded line of each model version, and the retrains
  psi_by_week.png      the PSI of each watched column per week, with the 0.25 "major" line
  alerts.png           alerts per type
  es_summary.json      document counts per index and event type, alert counts, and the field types in the mapping
"""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from data import DRIFT_COLUMNS  # noqa: E402
from drift import MAJOR  # noqa: E402

ES = os.environ.get("ES_URL", "http://elasticsearch:9200").rstrip("/")
OUT = Path(os.environ.get("OUTPUT_DIR", "outputs"))
MAE_RATIO_LIMIT = float(os.environ.get("MAE_RATIO_LIMIT", "1.5"))


def es(path: str, body: dict | None = None) -> dict:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(f"{ES}/{path}", data=data, method="POST" if body is not None else "GET",
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read())


def search(index: str, event_type: str, size: int = 1000) -> pd.DataFrame:
    """Every document of one event type, oldest first, from the most recent run in the index."""
    latest = es(f"{index}/_search", {"size": 1, "sort": [{"logged_at": "desc"}], "_source": ["run_id"]})
    run_id = latest["hits"]["hits"][0]["_source"]["run_id"]
    body = {"size": size, "sort": [{"@timestamp": "asc"}],
            "query": {"bool": {"filter": [{"term": {"event_type.keyword": event_type}},
                                          {"term": {"run_id.keyword": run_id}}]}}}
    hits = es(f"{index}/_search", body)["hits"]["hits"]
    return pd.json_normalize([h["_source"] for h in hits])


def counts() -> dict:
    out = {}
    for index in ("ml-training", "ml-monitoring", "ml-unparsed"):
        try:
            body = {"size": 0, "aggs": {"types": {"terms": {"field": "event_type.keyword", "size": 50}}}}
            result = es(f"{index}/_search", body)
            out[index] = {"documents": result["hits"]["total"]["value"],
                          "by_event_type": {b["key"]: b["doc_count"] for b in result["aggregations"]["types"]["buckets"]}}
        except urllib.error.HTTPError as exc:
            out[index] = {"documents": 0, "note": f"{exc.code} {exc.reason}"}
    return out


def field_types() -> dict:
    """The mapping Elasticsearch built for a few fields: numbers must be numbers, times must be dates."""
    mapping = es("ml-monitoring/_mapping")["ml-monitoring"]["mappings"]["properties"]
    wanted = ["@timestamp", "event_time", "mae", "mae_ratio", "missing_share", "psi_max", "model_version"]
    out = {f: mapping.get(f, {}).get("type") for f in wanted}
    out.update({f"psi.{c}": mapping.get("psi", {}).get("properties", {}).get(c, {}).get("type") for c in DRIFT_COLUMNS})
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    batches = search("ml-monitoring", "batch_scored")
    retrains = search("ml-monitoring", "retrain_triggered")
    alerts = search("ml-monitoring", "alert")
    weeks = pd.to_datetime(batches["batch_week"])

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(weeks, batches["mae"], marker="o", markersize=3, label="weekly MAE (rentals per hour)")
    ax.step(weeks, batches["holdout_mae"] * MAE_RATIO_LIMIT, where="post", linestyle="--", color="tab:red",
            label=f"degraded line: {MAE_RATIO_LIMIT} x the model's hold-out MAE")
    for _, r in retrains.iterrows():
        ax.axvline(pd.Timestamp(r["batch_week"]) + pd.Timedelta(days=7), color="tab:green", alpha=0.6)
    ax.plot([], [], color="tab:green", label="retrain (new model version)")
    ax.set_title("Bike-demand model in 2012: weekly error, read back from Elasticsearch")
    ax.set_ylabel("MAE"), ax.legend(loc="upper left"), ax.grid(alpha=0.3)
    fig.tight_layout(), fig.savefig(OUT / "mae_by_week.png", dpi=120), plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.5))
    for column in DRIFT_COLUMNS:
        ax.plot(weeks, batches[f"psi.{column}"], label=column, linewidth=1.2)
    ax.axhline(MAJOR, color="black", linestyle="--", label=f"major drift ({MAJOR})")
    ax.set_yscale("symlog", linthresh=0.1), ax.set_ylim(bottom=0)
    ax.set_ylabel("PSI (vs the same month of training)")
    ax.set_title("Data drift per week: weather and demand drift, hour of day and working day do not")
    ax.legend(ncol=8, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08), frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout(), fig.savefig(OUT / "psi_by_week.png", dpi=120), plt.close(fig)

    by_type = alerts["alert_type"].value_counts()
    fig, ax = plt.subplots(figsize=(6, 3.5))
    by_type.plot.barh(ax=ax, color=["tab:orange", "tab:red", "tab:purple"][:len(by_type)])
    for i, value in enumerate(by_type):
        ax.text(value, i, f" {value}", va="center")
    ax.set_xlabel("alerts in 2012"), ax.set_ylabel(""), ax.set_title("Alerts per type")
    fig.tight_layout(), fig.savefig(OUT / "alerts.png", dpi=120), plt.close(fig)

    summary = {"indices": counts(), "alerts_by_type": by_type.to_dict(), "field_types": field_types(),
               "weeks": len(batches), "retrains": len(retrains),
               "first_timestamp": batches["@timestamp"].iloc[0], "last_timestamp": batches["@timestamp"].iloc[-1]}
    (OUT / "es_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
