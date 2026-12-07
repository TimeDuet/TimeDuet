# Human Baseline on a TimeDuet Test Subset

Human performance on 90 TimeDuet test queries, collected to calibrate model scores (e.g., the audio-only region IoU of 0.374 for TimeDuet-Qwen).

Collection closed on 2026-12-08. The final release contains 450 anonymized responses (5 participants × 90 queries); incomplete sessions are excluded from both the release and all reported scores.

## Protocol
- **Subset:** 30 test videos sampled with a fixed seed (`scripts/sample.py`, seed `20261203`). For each video, one query per temporal relation (aligned, audio lead, audio delay) is drawn, giving 90 queries. Audio-only and visual-only region scores use the 60 queries with nonzero offsets.
- **Task:** Participants watched each video with sound and marked every interval where the queried event is present in the audio stream, the visual stream, or both. This matches the instruction given to the models. Multiple intervals per query were allowed; overlapping intervals are merged.
- **Interface:** A web timeline tool (`annotation_tool/`). Videos are streamed from the public Hugging Face dataset, and ground-truth intervals are never sent to the browser. Event labels are shown in English with a Korean translation for reference.
- **Participants:** 5 volunteers (P1–P5) who completed all 90 queries. Partial submissions are not included.

## Results (final; mean ± SD over 5 complete participants)

| mIoU | R@0.3 | R@0.5 | R@0.7 | A-IoU | V-IoU | AV overlap | Audio-only | Visual-only |
|---|---|---|---|---|---|---|---|---|
| 0.756 ± 0.033 | 0.873 ± 0.046 | 0.842 ± 0.035 | 0.744 ± 0.044 | 0.785 ± 0.040 | 0.751 ± 0.039 | 0.800 ± 0.042 | 0.686 ± 0.046 | 0.572 ± 0.113 |

Per-participant scores are in `data/scores.json`.

## Files
- `data/annotations.jsonl`: one row per (participant, task), complete participants only, with the merged intervals in seconds, the time spent, and an optional note. Participant identities have been removed.
- `data/tasks.json`: the 90 sampled queries (`query_id` refers to `data/test.jsonl` in the Hugging Face dataset).
- `data/subset_gt.json`: ground-truth intervals for these queries, copied from the public test split.
- `scripts/score.py`: implements Eqs. (1)–(6) of the paper. Usage: `python3 scripts/score.py <export.json> data/subset_gt.json`.
- `annotation_tool/`: source for the Cloudflare Worker + D1 + static-page annotation tool. Deployment secrets are not included.

The example Wrangler configuration omits production identifiers. The optional monitoring scripts under `annotation_tool/ops/` are archived, not active; the closure handler returns HTTP 410 for every route.
