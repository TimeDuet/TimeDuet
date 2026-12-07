"""Build the 90-query human-evaluation subset (30 videos x 3 temporal relations)."""
import json, random, sys, pathlib
SEED = 20261203
root = pathlib.Path(sys.argv[1])
rows = [json.loads(l) for l in open(root / "private/test.jsonl")]
by_video = {}
for r in rows:
    by_video.setdefault(r["sample_id"], []).append(r)
rng = random.Random(SEED)
vids = sorted(by_video)
picked = rng.sample(vids, 30)
HF = "https://huggingface.co/datasets/TimeDuet/TimeDuet/resolve/main/"
tasks, gt = [], {}
for vi, sid in enumerate(picked):
    qs = by_video[sid]
    chosen = []
    for rel in ("aligned", "audio_lead", "audio_delay"):
        cand = sorted([q for q in qs if q["temporal_relation"] == rel], key=lambda q: q["query_id"])
        chosen.append(rng.choice(cand))
    rng.shuffle(chosen)
    for q in chosen:
        tid = f"t{len(tasks)+1:03d}"
        tasks.append({"task_id": tid, "video_index": vi + 1, "query_id": q["query_id"],
                      "video_url": HF + q["video"], "query": q["query"], "duration": q["duration_sec"]})
        gt[tid] = {k: q[k] for k in ("query_id", "temporal_relation", "audio_shift_sec", "audio_gt",
                                       "visual_gt", "total_gt", "av_overlap_gt", "duration_sec")}
json.dump({"seed": SEED, "tasks": tasks}, open(root / "public/tasks.json", "w"), ensure_ascii=False, indent=1)
json.dump(gt, open(root / "private/gt.json", "w"), ensure_ascii=False, indent=1)
from collections import Counter
print(len(tasks), Counter(g["temporal_relation"] for g in gt.values()), len({t["video_url"] for t in tasks}))
