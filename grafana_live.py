import os
import time
import base64
from datetime import datetime, timezone


from influxdb_client import InfluxDBClient, Point, WritePrecision
from influxdb_client.client.write_api import SYNCHRONOUS

import requests  # pip install requests

# from secret import API_TOKEN, ORG, BUCKET, URL
from secret import API_TOKEN, URL, ORG, BUCKET


def push_grafana_live(measurement: str, tags: dict, fields: dict, ts_ns: int) -> None:
    """
    Push a single line of Influx line protocol to Grafana Live HTTP push.
    Uses env vars:
      - GRAFANA_URL (e.g., https://joeysp83.grafana.net)
      - GRAFANA_TOKEN (service account token)
      - GRAFANA_STREAM_ID (default: duckie)
    """
    # grafana_url = os.getenv("GRAFANA_URL")
    # grafana_token = os.getenv("GRAFANA_TOKEN")
    # stream_id = os.getenv("GRAFANA_STREAM_ID", "duckie")

    grafana_url = URL
    grafana_token = API_TOKEN
    stream_id = "duckie"
    

    if not grafana_url or not grafana_token:
        # Live push is optional; don't crash ingestion if not configured.
        return

    # Build line protocol: measurement,tagk=tagv fieldk=fieldv,field2=... timestamp
    # NOTE: Influx line protocol strings need escaping for commas/spaces; keep tags simple.
    tag_str = ",".join([f"{k}={v}" for k, v in tags.items()]) if tags else ""
    field_parts = []
    for k, v in fields.items():
        if isinstance(v, bool):
            field_parts.append(f"{k}={str(v).lower()}")
        elif isinstance(v, int):
            # Influx line protocol integers must have trailing 'i'
            field_parts.append(f"{k}={v}i")
        elif isinstance(v, float):
            field_parts.append(f"{k}={v}")
        else:
            continue

    if not field_parts:
        return

    field_str = ",".join(field_parts)
    if tag_str:
        line = f"{measurement},{tag_str} {field_str} {ts_ns}"
    else:
        line = f"{measurement} {field_str} {ts_ns}"

    endpoint = f"{grafana_url.rstrip('/')}/api/live/push/{stream_id}"
    headers = {"Authorization": f"Bearer {grafana_token}"}

    try:
        resp = requests.post(endpoint, headers=headers, data=line.encode("utf-8"), timeout=2)
        # 200 or 204 are success; don't crash if Grafana hiccups
        if resp.status_code not in (200, 204):
            print(f"[GrafanaLive] Push failed {resp.status_code}: {resp.text[:200]}")
    except Exception as e:
        print(f"[GrafanaLive] Push error: {e}")


def main():
   
    velocity = 0  

    while True:
        
        # Timestamp in ns (UTC)
        ts_ns = time.time_ns()

        # Push to Grafana Live (current state only)
        # Channel will be: stream/<stream_id>/telemetry  (e.g., stream/duckie/telemetry)
        push_grafana_live(
            measurement="telemetry",
            tags={"drone_id": "DD24-B"},
            fields={
                "velocity": velocity,
            },
            ts_ns=ts_ns,
        )

        velocity += 1

if __name__ == "__main__":
    main()