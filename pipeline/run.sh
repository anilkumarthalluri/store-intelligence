#!/usr/bin/env bash
# run.sh — Full pipeline: CCTV clips + POS data → events → API ingest
# Usage: bash run.sh [DATA_DIR] [EVENTS_DIR]
# Example: bash run.sh ../data ../data/events

set -euo pipefail

DATA_DIR="${1:-../data}"
EVENTS_DIR="${2:-../data/events}"
API_URL="${API_URL:-http://localhost:8000}"
CLIPS_DIR="${DATA_DIR}/clips"
STORE_ID="ST1008"
CLIP_START="${CLIP_START:-2026-04-10T20:10:00Z}"

mkdir -p "${EVENTS_DIR}"

echo "=== Store Intelligence Pipeline — Brigade Bangalore (ST1008) ==="
echo "Data:   ${DATA_DIR}"
echo "Events: ${EVENTS_DIR}"
echo "API:    ${API_URL}"
echo ""

# ── Step 1: CCTV detection (OpenCV MOG2 pipeline) ─────────────────────────
if [[ -d "${CLIPS_DIR}" ]] && ls "${CLIPS_DIR}"/CAM_*.mp4 &>/dev/null 2>&1; then
    echo "[1/3] Running CCTV detection pipeline on clips in ${CLIPS_DIR}..."
    python3 detect_opencv.py \
        --clips-dir "${CLIPS_DIR}" \
        --output "${EVENTS_DIR}/ST1008_cctv_events.jsonl" \
        --start-time "${CLIP_START}"
    echo "      CCTV events: $(wc -l < ${EVENTS_DIR}/ST1008_cctv_events.jsonl)"
elif ls /mnt/user-data/uploads/CAM_*.mp4 &>/dev/null 2>&1; then
    echo "[1/3] Running CCTV detection on uploaded clips..."
    python3 detect_opencv.py \
        --clips-dir /mnt/user-data/uploads \
        --output "${EVENTS_DIR}/ST1008_cctv_events.jsonl" \
        --start-time "${CLIP_START}"
    echo "      CCTV events: $(wc -l < ${EVENTS_DIR}/ST1008_cctv_events.jsonl)"
else
    echo "[1/3] No CAM_*.mp4 clips found, skipping CCTV detection"
fi

# ── Step 2: POS-derived events (full-day coverage) ────────────────────────
POS_CSV=$(find "${DATA_DIR}" -name "Brigade_Bangalore_*.csv" 2>/dev/null | head -1)
if [[ -n "${POS_CSV}" ]]; then
    echo "[2/3] Generating events from POS data: $(basename ${POS_CSV})"
    python3 pos_integrator.py \
        --pos-csv "${POS_CSV}" \
        --output "${EVENTS_DIR}/ST1008_pos_events.jsonl"
    echo "      POS events: $(wc -l < ${EVENTS_DIR}/ST1008_pos_events.jsonl)"
else
    echo "[2/3] No POS CSV found, skipping POS integration"
fi

# ── Step 3: Concatenate all events and ingest ─────────────────────────────
echo "[3/3] Ingesting all events into API at ${API_URL}..."

ALL_EVENTS="${EVENTS_DIR}/all_events.jsonl"
# Merge and deduplicate by event_id
python3 - << 'PYEOF'
import json, os, sys

events_dir = os.environ.get("EVENTS_DIR", "../data/events")
all_events_path = os.path.join(events_dir, "all_events.jsonl")

seen_ids = set()
all_events = []

for fname in sorted(os.listdir(events_dir)):
    if not fname.endswith(".jsonl") or fname == "all_events.jsonl":
        continue
    fpath = os.path.join(events_dir, fname)
    with open(fpath) as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try:
                evt = json.loads(line)
                if evt["event_id"] not in seen_ids:
                    seen_ids.add(evt["event_id"])
                    all_events.append(evt)
            except Exception as e:
                print(f"  WARN: skipping malformed line in {fname}: {e}", file=sys.stderr)

all_events.sort(key=lambda e: e["timestamp"])

with open(all_events_path, "w") as f:
    for evt in all_events:
        f.write(json.dumps(evt) + "\n")

print(f"  Merged {len(all_events)} unique events from {events_dir}")
PYEOF
export EVENTS_DIR="${EVENTS_DIR}"

TOTAL=$(wc -l < "${ALL_EVENTS}")
echo "      Total events to ingest: ${TOTAL}"

# Ingest in batches of 500
export ALL_EVENTS="${ALL_EVENTS}"
export API_URL="${API_URL}"
python3 - << 'PYEOF'
import json, urllib.request, sys, os

api_url = os.environ["API_URL"]
all_events_path = os.environ["ALL_EVENTS"]

with open(all_events_path) as f:
    all_events = [json.loads(l) for l in f if l.strip()]

accepted = rejected = dupes = 0
batch_size = 500

for i in range(0, len(all_events), batch_size):
    batch = all_events[i:i+batch_size]
    payload = json.dumps({"events": batch}).encode()
    req = urllib.request.Request(
        f"{api_url}/events/ingest", data=payload,
        headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            r = json.loads(resp.read())
            accepted += r.get("accepted", 0)
            rejected += r.get("rejected", 0)
            dupes    += r.get("duplicate_skipped", 0)
            print(f"  Batch {i//batch_size+1}: accepted={r.get('accepted')} dupes={r.get('duplicate_skipped')}")
    except Exception as e:
        print(f"  ERROR batch {i//batch_size+1}: {e}", file=sys.stderr)

print(f"\nIngest complete: accepted={accepted} rejected={rejected} duplicates_skipped={dupes}")
PYEOF

echo ""
echo "=== Pipeline complete ==="
echo "  curl ${API_URL}/stores/${STORE_ID}/metrics | python3 -m json.tool"
echo "  curl ${API_URL}/stores/${STORE_ID}/funnel  | python3 -m json.tool"
echo "  curl ${API_URL}/stores/${STORE_ID}/heatmap | python3 -m json.tool"
echo "  curl ${API_URL}/health | python3 -m json.tool"
