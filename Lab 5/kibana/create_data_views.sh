#!/usr/bin/env bash
# Create the Kibana data views for the lab's indices, once Kibana answers. Safe to run again (override).
# The original lab left this to be done by hand in Kibana.
set -euo pipefail
KIBANA="${KIBANA_URL:-http://kibana:5601}"

for attempt in $(seq 1 60); do
  if curl -fs "$KIBANA/api/status" | grep -q '"level":"available"'; then break; fi
  echo "waiting for Kibana (attempt $attempt)"; sleep 5
done

create() {   # id, index pattern, name
  curl -fsS -X POST "$KIBANA/api/data_views/data_view" \
    -H 'kbn-xsrf: true' -H 'Content-Type: application/json' \
    -d "{\"override\": true, \"data_view\": {\"id\": \"$1\", \"title\": \"$2\", \"name\": \"$3\",
         \"timeFieldName\": \"@timestamp\", \"allowNoIndex\": true}}" > /dev/null
  echo "data view ready: $3 ($2)"
}

create ml-monitoring ml-monitoring "ML monitoring: scored weeks, drift and alerts"
create ml-training   ml-training   "ML training: runs and candidates"
create ml-unparsed   ml-unparsed   "Log lines Logstash could not parse"
