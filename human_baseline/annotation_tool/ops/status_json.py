"""Print JSON status for the watcher: complete annotators, counts, and mean scores (read-only)."""
import json, os, sys, urllib.request, collections, statistics as st, pathlib
root = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root.parent / "scripts")); import score
tok = (pathlib.Path.home() / ".config/timeduet-human-eval/admin_token").read_text().strip()
req = urllib.request.Request(f"{os.environ['EVAL_BASE_URL'].rstrip('/')}/api/export?admin={tok}", headers={"User-Agent": "timeduet-watch/1.0 (curl-compatible)"})
d = json.load(urllib.request.urlopen(req, timeout=20))
gt = json.load(open(root.parent / "data/subset_gt.json"))
by = collections.defaultdict(dict)
for r in d["rows"]: by[r["annotator"]][r["task_id"]] = r
complete = sorted(a for a, t in by.items() if len(t) == len(gt))
per = {a: score.summarize([score.score_one(by[a][t]["intervals"], gt[t]) for t in sorted(by[a])]) for a in complete}
keys = ["mIoU", "A-IoU", "V-IoU", "Audio-only", "Visual-only"]
mean = {k: [round(st.mean(per[a][k] for a in complete), 3), round(st.stdev(per[a][k] for a in complete), 3) if len(complete) > 1 else 0] for k in keys} if complete else {}
last = {a: max(r["updated_at"] for r in t.values()) for a, t in by.items()}
print(json.dumps({"complete": complete, "counts": {a: len(t) for a, t in by.items()}, "last": last, "per": {a: {k: round(per[a][k], 3) for k in keys} for a in complete}, "mean": mean}, ensure_ascii=False))
