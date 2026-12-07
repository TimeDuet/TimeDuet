"""Long-running watcher: every 10 min, print one line when a new annotator reaches 90/90.
Output lines: 'NEW_COMPLETE <json>' or 'WATCH_ERROR <msg>' (after 3 consecutive failures, once)."""
import json, subprocess, sys, time, pathlib
root = pathlib.Path(__file__).resolve().parent
state_p = pathlib.Path.home() / ".local/share/timeduet-human-eval/watch_state.json"
state_p.parent.mkdir(parents=True, exist_ok=True)
state = json.loads(state_p.read_text()) if state_p.exists() else {"known": []}
fails, alerted = 0, False
INTERVAL = int(sys.argv[1]) if len(sys.argv) > 1 else 600
print("WATCH_START known=" + ",".join(state["known"]), flush=True)
while True:
    try:
        out = subprocess.run([sys.executable, "-I", str(root / "status_json.py")], capture_output=True, text=True, timeout=60, check=True).stdout
        s = json.loads(out)
        fails, alerted = 0, False
        newly = [a for a in s["complete"] if a not in state["known"]]
        if newly:
            state["known"] = sorted(set(state["known"]) | set(s["complete"]))
            state_p.write_text(json.dumps(state, ensure_ascii=False))
            print("NEW_COMPLETE " + json.dumps({"newly": newly, **s}, ensure_ascii=False), flush=True)
    except Exception as e:
        fails += 1
        if fails >= 3 and not alerted:
            alerted = True
            print(f"WATCH_ERROR {fails} consecutive failures: {str(e)[:300]}", flush=True)
    time.sleep(INTERVAL)
