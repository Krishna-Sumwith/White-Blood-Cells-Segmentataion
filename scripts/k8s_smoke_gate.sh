#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "$0")/.." && pwd)"
sample_image="${SAMPLE_IMAGE:-$repo_root/sample predictions/wbc_prediction-1.jpg}"
max_p95_ms="${MAX_P95_MS:-25000}"
local_port="${LOCAL_PORT:-18080}"
base_url="http://127.0.0.1:$local_port"

if [[ ! -r "$sample_image" ]]; then
    echo "Cannot read prediction input $sample_image" >&2
    exit 1
fi
if [[ ! "$max_p95_ms" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
    echo "MAX_P95_MS must be a non-negative number of milliseconds" >&2
    exit 1
fi

scratch="$(mktemp -d)"
forward_pid=
cleanup() {
    if [[ -n "$forward_pid" ]]; then
        kill "$forward_pid" 2>/dev/null || true
        wait "$forward_pid" 2>/dev/null || true
    fi
    rm -f -- "$scratch/port-forward.log" "$scratch/before.prom" "$scratch/after.prom" "$scratch/latencies"
    rmdir -- "$scratch"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

kubectl port-forward --address 127.0.0.1 svc/rfdetr-service "$local_port:80" \
    >"$scratch/port-forward.log" 2>&1 &
forward_pid=$!

http=(curl --fail --silent --show-error --noproxy '*' --max-time 30)
for attempt in {1..30}; do
    if ! kill -0 "$forward_pid" 2>/dev/null; then
        cat "$scratch/port-forward.log" >&2
        exit 1
    fi
    if grep -Fq "Forwarding from 127.0.0.1:$local_port" "$scratch/port-forward.log" &&
        "${http[@]}" --max-time 2 "$base_url/health" >/dev/null 2>&1; then
        break
    fi
    if [[ "$attempt" == 30 ]]; then
        echo "Timed out waiting for /health through the port-forward" >&2
        cat "$scratch/port-forward.log" >&2
        exit 1
    fi
    sleep 1
done

"${http[@]}" "$base_url/ready" >/dev/null
"${http[@]}" "$base_url/metrics" >"$scratch/before.prom"
grep -Fxq '# TYPE rfdetr_inference_duration_seconds histogram' "$scratch/before.prom"
grep -Fxq '# TYPE rfdetr_detections_total counter' "$scratch/before.prom"

for request in {1..10}; do
    "${http[@]}" --output /dev/null --write-out '%{time_total}\n' \
        --form "file=@$sample_image" "$base_url/predict" >>"$scratch/latencies"
done

"${http[@]}" "$base_url/metrics" >"$scratch/after.prom"
awk '
    $1 == "rfdetr_inference_duration_seconds_count" {
        if (FILENAME == ARGV[1]) { before = $2; found_before = 1 }
        else { after = $2; found_after = 1 }
    }
    END {
        if (!found_before || !found_after || after - before < 10) {
            print "Expected at least 10 timed ONNX calls" > "/dev/stderr"
            exit 1
        }
    }
' "$scratch/before.prom" "$scratch/after.prom"

# Nearest-rank percentiles. With 10 samples, p95 is the slowest request.
LC_ALL=C sort -g "$scratch/latencies" | LC_ALL=C awk -v limit="$max_p95_ms" '
    NR == 5 { p50 = $1 * 1000 }
    NR == 10 { p95 = $1 * 1000 }
    END {
        if (NR != 10) exit 1
        printf "10 predictions: p50=%.2f ms, p95=%.2f ms (limit=%.2f ms)\n", p50, p95, limit
        if (p95 > limit) exit 1
    }
'
