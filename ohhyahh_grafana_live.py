import time
import requests
import certifi

from secret import API_TOKEN, URL


def push_grafana_live(measurement: str, tags: dict, fields: dict, ts_ns: int) -> None:
    grafana_url = URL
    grafana_token = API_TOKEN
    stream_id = "duckie"

    if not grafana_url or not grafana_token:
        return

    tag_str = ",".join(f"{k}={v}" for k, v in tags.items()) if tags else ""

    field_parts = []
    for k, v in fields.items():
        if isinstance(v, bool):
            field_parts.append(f"{k}={str(v).lower()}")
        elif isinstance(v, int):
            field_parts.append(f"{k}={v}i")
        elif isinstance(v, float):
            field_parts.append(f"{k}={v}")
    if not field_parts:
        return

    field_str = ",".join(field_parts)

    if tag_str:
        line = f"{measurement},{tag_str} {field_str} {ts_ns}"
    else:
        line = f"{measurement} {field_str} {ts_ns}"

    endpoint = f"{grafana_url.rstrip('/')}/api/live/push/{stream_id}"

    requests.post(
        endpoint,
        headers={"Authorization": f"Bearer {grafana_token}"},
        data=line.encode("utf-8"),
        timeout=2,
        verify=certifi.where(),
    )


def main():
    velocity = 0
    height = 0

    while True:
        push_grafana_live(
            measurement="telemetry",
            tags={"drone_id": "DD24-B"},
            fields={"velocity": velocity,
                    "height": height,
                    
                    
                    
                    },
            
            ts_ns=time.time_ns(),
        )
        print("sent packet to grafana live: velocity:", velocity)

        velocity += 1
        height += 1

if __name__ == "__main__":
    main()
