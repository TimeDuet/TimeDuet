"""Score human annotations with the TimeDuet metrics (paper Eqs. 1-6).

usage: python3 -I score.py <export.json> <gt.json> [--per-annotator-csv out.csv]
Audio-only / Visual-only are averaged over nonzero-offset queries only (as in the paper).
"""
import json, sys, statistics as st

def norm(iv):
    iv = sorted([min(a, b), max(a, b)] for a, b in iv if abs(b - a) > 1e-9)
    out = []
    for a, b in iv:
        if out and a <= out[-1][1]: out[-1][1] = max(out[-1][1], b)
        else: out.append([a, b])
    return out
def length(iv): return sum(b - a for a, b in iv)
def inter(x, y):
    out, i, j = [], 0, 0
    while i < len(x) and j < len(y):
        a, b = max(x[i][0], y[j][0]), min(x[i][1], y[j][1])
        if a < b: out.append([a, b])
        if x[i][1] < y[j][1]: i += 1
        else: j += 1
    return out
def union(x, y): return norm(x + y)
def minus(x, y):
    out = []
    for a, b in x:
        cur = [[a, b]]
        for c, d in y:
            nxt = []
            for p, q in cur:
                if d <= p or c >= q: nxt.append([p, q]); continue
                if c > p: nxt.append([p, c])
                if d < q: nxt.append([d, q])
            cur = nxt
        out += cur
    return norm(out)
def iou(p, g):
    p, g = norm(p), norm(g)
    u = length(union(p, g))
    return length(inter(p, g)) / u if u > 0 else 0.0

def score_one(P, gt):
    A, V = norm(gt["audio_gt"]), norm(gt["visual_gt"])
    T = union(A, V); O = inter(A, V)
    sym = union(minus(A, V), minus(V, A))
    r = {"T": iou(P, T),
         "A": iou(minus(P, minus(V, A)), A),
         "V": iou(minus(P, minus(A, V)), V),
         "AVO": iou(minus(P, sym), O)}
    if gt["temporal_relation"] != "aligned":
        r["AO"] = iou(minus(P, V), minus(A, V))
        r["VO"] = iou(minus(P, A), minus(V, A))
    return r

def summarize(scores):
    m = lambda k: st.mean(s[k] for s in scores if k in s) if any(k in s for s in scores) else float("nan")
    Ts = [s["T"] for s in scores]
    return {"n": len(scores), "mIoU": m("T"), "R@0.3": st.mean(t >= .3 for t in Ts), "R@0.5": st.mean(t >= .5 for t in Ts),
            "R@0.7": st.mean(t >= .7 for t in Ts), "A-IoU": m("A"), "V-IoU": m("V"), "AV overlap": m("AVO"),
            "Audio-only": m("AO"), "Visual-only": m("VO"), "n_nonzero": sum("AO" in s for s in scores)}

if __name__ == "__main__":
    exp, gt = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
    by = {}
    for r in exp["rows"]:
        by.setdefault(r["annotator"], {})[r["task_id"]] = r["intervals"]
    allrows = []
    for a, preds in sorted(by.items()):
        sc = [score_one(preds[t], gt[t]) for t in sorted(preds) if t in gt]
        s = summarize(sc)
        if len(sc) == len(gt): allrows.append(s)
        print(a, "complete" if len(sc) == len(gt) else f"PARTIAL {len(sc)}/{len(gt)}", {k: round(v, 3) if isinstance(v, float) else v for k, v in s.items()})
    if len(allrows) > 1:
        keys = ["mIoU", "R@0.3", "R@0.5", "R@0.7", "A-IoU", "V-IoU", "AV overlap", "Audio-only", "Visual-only"]
        print(f"MEAN±SD over {len(allrows)} complete annotators:", {k: f"{st.mean(r[k] for r in allrows):.3f}±{st.stdev(r[k] for r in allrows):.3f}" for k in keys})
