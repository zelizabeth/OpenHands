#!/usr/bin/env python3
"""
score_live.py - compare live_transcript.txt (from live_jsl.py run on a VIDEO) with your labels.csv.

    python score_live.py --video-id dK5lqNn2Qhg --mmss

Each recognised word is emitted at the END of a ~2.5 s window, so the sign it refers to lies in the
2.5 s before the printed time. An event counts as:
    correct     overlaps a labelled sign with the same word
    wrong word  overlaps labelled sign(s), but none with that word
    no label    overlaps nothing you labelled (the signer may be signing words outside your 15)
A labelled sign is "found" if some correct event overlaps it.
Uses only the standard library. Run it from anywhere; pass paths if the defaults do not fit.
"""
import argparse
import csv
import sys
from collections import Counter, defaultdict


def parse_time(text, mmss=False):
    t = str(text).strip()
    if ":" in t:
        secs = 0.0
        for part in t.split(":"):
            secs = secs * 60 + float(part)
        return secs
    if mmss:
        whole, _, frac = t.partition(".")
        return int(whole or 0) * 60 + (int((frac + "0")[:2]) if frac else 0)
    return float(t)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video-id", required=True)
    ap.add_argument("--labels", default="../jsl_data/labels/labels.csv")
    ap.add_argument("--transcript", default="live_transcript.txt")
    ap.add_argument("--mmss", action="store_true", help="labels.csv times are minutes.seconds like 1.45")
    ap.add_argument("--window", type=float, default=2.5, help="seconds before an event that it may refer to")
    ap.add_argument("--min-overlap", type=float, default=0.3)
    args = ap.parse_args()

    segs = []
    with open(args.labels, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if (r.get("video_id") or "").strip() != args.video_id:
                continue
            try:
                segs.append((parse_time(r["start_sec"], args.mmss), parse_time(r["end_sec"], args.mmss),
                             r["gloss"].strip().lower()))
            except (ValueError, KeyError):
                pass
    if not segs:
        sys.exit(f"No labelled rows for {args.video_id} in {args.labels}")

    events = []
    with open(args.transcript, encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3:
                events.append((float(p[0].rstrip("s")), p[1].strip().lower(), float(p[2])))

    def overlap(seg, t):
        return min(seg[1], t) - max(seg[0], t - args.window)

    outcome = Counter()
    found = set()
    first, last = min(s[0] for s in segs), max(s[1] for s in segs)
    inside = Counter()
    for t, gloss, conf in events:
        hits = [i for i, s in enumerate(segs) if overlap(s, t) >= args.min_overlap]
        if not hits:
            kind = "no label"
        elif any(segs[i][2] == gloss for i in hits):
            kind = "correct"
            found.update(i for i in hits if segs[i][2] == gloss)
        else:
            kind = "wrong word"
        outcome[kind] += 1
        if first - args.window <= t <= last + args.window:
            inside[kind] += 1

    n = len(events)
    print(f"Video {args.video_id}: {len(segs)} labelled signs between {first:.0f}s and {last:.0f}s")
    print(f"Events from the live run: {n}\n")
    for kind in ("correct", "wrong word", "no label"):
        print(f"  {kind:<11} {outcome[kind]:>3}  ({outcome[kind] / max(n, 1):.0%})")
    m = sum(inside.values())
    print(f"\nOnly inside the labelled stretch ({m} events):")
    for kind in ("correct", "wrong word", "no label"):
        print(f"  {kind:<11} {inside[kind]:>3}  ({inside[kind] / max(m, 1):.0%})")
    print(f"\nLabelled signs found: {len(found)} of {len(segs)} ({len(found) / len(segs):.0%})")

    per = defaultdict(lambda: [0, 0])
    for i, s in enumerate(segs):
        per[s[2]][0] += 1
        per[s[2]][1] += i in found
    print("\nPer word (found / labelled):")
    for g, (tot, hit) in sorted(per.items(), key=lambda kv: -kv[1][0]):
        print(f"  {g:<22} {hit}/{tot}")
    said = Counter(e[1] for e in events)
    print("\nWords the model said most:", ", ".join(f"{g} x{c}" for g, c in said.most_common(5)))


if __name__ == "__main__":
    main()