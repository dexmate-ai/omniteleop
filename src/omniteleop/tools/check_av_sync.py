#!/usr/bin/env python
"""Check whether the action / state / video timestamps in an mcap line up.

Fully offline and decodes no image data — it reads only the timestamp index,
so it is fast.

Each topic's timestamps are nearest-neighbour matched against a reference
timeline (the first action topic by default). Reports the median / p95 / max
absolute offset, plus the *signed* median, which separates a systematic lag
(compensable after the fact) from random jitter (not).

Usage:
    python check_av_sync.py recordings/episode_XXXX
    python check_av_sync.py recordings/episode_XXXX --ref /robot/action/left_arm/qpos
    python check_av_sync.py recordings/episode_XXXX --tol 5     # fixed threshold (ms);
                                                               # omit for a rate-relative one
    python check_av_sync.py recordings/episode_XXXX --warmup 0  # keep the startup transient
"""

import argparse
import sys

import numpy as np

from dexdata.mcap_utils.streaming_reader import nearest_ref_to_src

VIDEO_PREFIX = "/camera/"
ACTION_PREFIXES = ("/robot/action/", "/chassis/action/")
STATE_PREFIX = "/robot/state/"

# Field names topic_timestamps() may expose, probed in priority order.
RECV_ATTRS = ("recv_ns", "receive_ns", "receive_time_ns")
PUB_ATTRS = ("pub_ns", "publish_ns", "publish_time_ns", "timestamp_ns", "log_time_ns")

# Rate-relative threshold for a video stream's p95 offset. Sampling an
# independent, unsynchronised periodic source gives an "age" that is roughly
# uniform over [0, T], so p95(age) ~ NYQUIST_P95_FRAC x frame period. The
# threshold is REL_TOL_MULT times that, leaving room for real jitter: about
# 19.8ms at 60fps, 39.7ms at 30fps. A fixed 5ms threshold was unreachable at
# 60fps no matter how well the rig was synchronised.
NYQUIST_P95_FRAC = 0.95
REL_TOL_MULT = 1.3


def _pick(obj, names):
    for n in names:
        v = getattr(obj, n, None)
        if v is not None and len(np.atleast_1d(v)):
            return np.asarray(v, dtype=np.int64), n
    return None, None


def nearest_delta(ref: np.ndarray, src: np.ndarray) -> np.ndarray:
    """For each point in ref, find the nearest in src; signed (src - ref) in ns.

    The index lookup is dexdata's ``nearest_ref_to_src`` — same rule, same
    tie-break; this only turns the indices into a signed delta.
    """
    return src[nearest_ref_to_src(ref, src)] - ref


def kind(topic: str) -> str:
    if topic.startswith(VIDEO_PREFIX):
        return "video"
    if topic.startswith(ACTION_PREFIXES):
        return "action"
    if topic.startswith(STATE_PREFIX):
        return "state"
    return "other"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("episode")
    ap.add_argument("--ref", default=None, help="reference topic (default: the first action topic)")
    ap.add_argument("--tol", type=float, default=None,
                    help="fixed pass/fail threshold for video streams (ms). Omit to "
                         "derive one from each stream\'s own frame rate "
                         "(%.2g x %.2g x frame period)" % (REL_TOL_MULT, NYQUIST_P95_FRAC))
    ap.add_argument("--warmup", type=int, default=1,
                    help="skip this many leading points of the reference timeline when "
                         "computing median/p95/max (the startup transient before "
                         "alignment and motion begin is not steady-state jitter). "
                         "\'start offset\' is unaffected. Default 1; 0 disables")
    ap.add_argument("--use", choices=["pub", "recv"], default="pub",
                    help="which timestamp to use. pub (the default) = the timestamp each "
                         "source reported for itself, and the only mode that measures real "
                         "alignment; recv = the recorder's per-tick write time, which is "
                         "identical across topics by construction, so every alignment column "
                         "comes out zero - a debug/control mode, not a measurement")
    args = ap.parse_args()

    from dexdata.mcap_utils.streaming_reader import StreamingReader

    reader = StreamingReader(args.episode)
    topics = sorted({s.topic for s in reader.spec.signals})

    # Collect timestamps (no image decoding).
    ts, pub_field = {}, None
    for t in topics:
        try:
            tt = reader.topic_timestamps(t)
        except Exception as e:
            print(f"[skip] {t}: {e}", file=sys.stderr)
            continue
        recv, _ = _pick(tt, RECV_ATTRS)
        pub, pf = _pick(tt, PUB_ATTRS)
        if recv is None and pub is None:
            continue
        ts[t] = {"recv": recv, "pub": pub}
        pub_field = pub_field or pf

    if not ts:
        print("ERROR: could not read timestamps from any topic", file=sys.stderr)
        return 1

    vids = [t for t in ts if kind(t) == "video"]
    acts = [t for t in ts if kind(t) == "action"]
    if not vids:
        print("WARNING: this episode has no video topics - nothing to align against.",
              file=sys.stderr)
    ref_topic = args.ref or (acts[0] if acts else next(iter(ts)))
    if ref_topic not in ts:
        print(f"ERROR: no such reference topic: {ref_topic}\nAvailable:\n  "
              + "\n  ".join(ts),
              file=sys.stderr)
        return 1

    def series(t):
        v = ts[t].get(args.use)
        return v if v is not None else ts[t].get("recv" if args.use == "pub" else "pub")

    ref = series(ref_topic)
    dur = (ref[-1] - ref[0]) / 1e9
    hz = (ref.size - 1) / dur if dur > 0 else float("nan")

    print(f"\nepisode : {args.episode}")
    print(f"reference : {ref_topic}   {ref.size} frames   {hz:.2f} Hz   {dur:.2f}s")
    print(f"timestamps: {args.use}" +
          (f"   ({pub_field} also present)"
           if pub_field and args.use == "recv" else ""))
    if args.use == "recv":
        print("            NOTE: recv is stamped by the recorder once per tick, identically across topics.")
        print("            An all-zero column is therefore built in, not evidence of real sync.")
        print("            You asked for this mode explicitly; it is a control, not a measurement.")
        print("            Drop --use recv to go back to the real measurement.")

    # publish_ts is best-effort: a driver that reports none leaves 0, and an
    # action with no real command timestamp falls back to the tick time. Screen
    # for that first, or pub mode computes pretty but meaningless numbers.
    if args.use == "pub":
        print("\npublish_ns validity - does each topic carry a timestamp from its own source?")
        for t in topics:
            if t not in ts or ts[t].get("pub") is None:
                continue
            pub, recv = ts[t]["pub"], ts[t].get("recv")
            zero = int((pub == 0).sum())
            same = int((pub == recv).sum()) if recv is not None else -1
            note = ("no source timestamp - fell back to the recorder tick time"
                    if same == pub.size
                    else f"{zero} entries are 0 - the driver reported nothing there"
                    if zero
                    else "OK - carries its own source timestamp")
            print(f"  {t:<44}{note}")

    print("\nColumn guide")
    print("  start off : This topic's first timestamp minus the reference's first.")
    print("              A one-off startup offset, never affected by --warmup.")
    print("  med |off| : Median absolute gap to the nearest reference tick.")
    print("              This is the typical age of the value when the recorder sampled it.")
    print("  p95 / max : The same gap at the 95th percentile and at its worst.")
    print("  bias      : Median signed gap, measured as (this topic - reference).")
    print("              A negative value means this topic is stamped before the reference tick.")
    print("              Read it against med |off| to tell a steady offset from random jitter.")
    print("              Similar magnitudes mean a consistent lead or lag that downstream can shift out.")
    print("              A bias near zero while med |off| is large means jitter, which cannot be corrected.")
    print("  age med   : Median of (write time - capture time) for the SAME message.")
    print("              This is the true staleness of the value at the moment it was written.")
    print("              Unlike med |off| it is matched by message, not to the nearest tick,")
    print("              so a lag of a whole frame period or more shows up here and nowhere else.")
    print("              Negative means the value is newer than the tick timestamp it was filed under.")
    print("  age p95   : The same staleness at the 95th percentile.")

    hdr = (f"{'topic':<40}{'kind':>7}{'n':>6}{'Hz':>7}"
           f"{'start off':>11}{'med |off|':>11}{'p95':>10}{'max':>10}{'bias':>12}"
           f"{'age med':>11}{'age p95':>11}")
    print("\n" + hdr)
    print("-" * len(hdr))

    rows = []
    for t in topics:
        if t not in ts:
            continue
        src = series(t)
        if src is None or (src == 0).all():
            rows.append((t, kind(t), 0 if src is None else src.size,
                         float("nan"), None, None, None, None, "no timestamp",
                         None, None))
            continue
        d = nearest_delta(ref, src) / 1e6                      # ms, signed
        # Drop the leading points before computing median/p95/max: the offset at
        # startup (before alignment and motion begin) is a real but one-off
        # transient, not steady-state jitter, and including it makes max and p95
        # look far worse than the running system. 'start off' is computed
        # separately from the raw src[0]-ref[0] and is unaffected, so the startup
        # delay itself is still reported honestly.
        skip = min(max(args.warmup, 0), d.size - 1) if d.size > 1 else 0
        d_stat = d[skip:] if skip > 0 else d
        a = np.abs(d_stat)
        t_dur = (src[-1] - src[0]) / 1e9
        t_hz = (src.size - 1) / t_dur if t_dur > 0 else float("nan")
        start = (src[0] - ref[0]) / 1e6
        med = float(np.median(d_stat))
        sign = "same tick" if abs(med) < 0.05 else f"{med:+.1f}ms"

        # True staleness, paired by message rather than by nearest neighbour.
        # nearest_delta slides to an adjacent reference tick, which silently
        # absorbs any lag of a whole period or more; this does not.
        recv_s, pub_s = ts[t].get("recv"), ts[t].get("pub")
        age_med = age_p95 = None
        if (recv_s is not None and pub_s is not None
                and recv_s.size == pub_s.size and not (pub_s == 0).all()
                and not np.array_equal(recv_s, pub_s)):
            age = (recv_s - pub_s)[skip:] / 1e6
            age_med = float(np.median(age))
            age_p95 = float(np.percentile(age, 95))

        rows.append((t, kind(t), src.size, t_hz, start,
                     float(np.median(a)), float(np.percentile(a, 95)),
                     float(a.max()), sign, age_med, age_p95))

    def cell(v, w, suf="ms"):
        return f"{'-':>{w}}" if v is None else f"{v:>{w-len(suf)}.2f}{suf}"

    for r in rows:
        hz = "      -" if r[3] != r[3] else f"{r[3]:>7.1f}"
        print(f"{r[0]:<40}{r[1]:>7}{r[2]:>6}{hz}"
              f"{cell(r[4],11)}{cell(r[5],11)}{cell(r[6],10)}{cell(r[7],10)}{r[8]:>12}"
              f"{cell(r[9],11)}{cell(r[10],11)}")

    # Cameras against each other.
    if len(vids) > 1:
        print("\nCamera-to-camera phase offset (baseline = first stream):")
        valid = [v for v in vids
                 if series(v) is not None and not (series(v) == 0).all()]
        base = series(valid[0]) if valid else None
        for v in valid[1:]:
            s = series(v)
            d = np.abs(nearest_delta(base, s)) / 1e6
            print(f"  {valid[0].split('/')[2]:>12} vs {v.split('/')[2]:<12}"
                  f" median {np.median(d):.2f}ms   p95 {np.percentile(d,95):.2f}ms")

    print(f"\n{'-' * 60}")
    if vids:
        bad = []
        checked = []
        for r in rows:
            t, k, hz, p95 = r[0], r[1], r[3], r[6]
            if k != "video" or p95 is None:
                continue
            if args.tol is not None:
                tol_ms = args.tol
            elif hz == hz and hz > 0:
                tol_ms = REL_TOL_MULT * NYQUIST_P95_FRAC * (1000.0 / hz)
            else:
                continue  # no usable rate, so no relative threshold; skip the verdict
            checked.append(t)
            if p95 > tol_ms:
                bad.append((t, p95, tol_ms))

        if not checked:
            print("\u26a0\ufe0f  WARNING: no video stream could be judged (frame rate unavailable)")
        elif not bad:
            if args.tol is not None:
                print(f"\u2705 PASS: every video stream's p95 offset is within the "
                      f"fixed {args.tol:g}ms threshold")
            else:
                print(f"\u2705 PASS: every video stream's p95 offset is within the threshold "
                      f"derived from its own frame rate "
                      f"({REL_TOL_MULT:g} x {NYQUIST_P95_FRAC:g} x frame period)")
        else:
            print("\u26a0\ufe0f  WARNING: these video streams exceed their p95 threshold:")
            for t, p95, tol_ms in bad:
                print(f"   {t:<40} p95={p95:.2f}ms > threshold {tol_ms:.2f}ms")

        # The verdict above is about alignment, which med |off| answers. Staleness
        # is a separate question that only age can answer, so report it separately
        # rather than letting a PASS imply the frames were fresh.
        stale = [(r[0], r[10], REL_TOL_MULT * NYQUIST_P95_FRAC * (1000.0 / r[3]))
                 for r in rows
                 if r[1] == "video" and r[10] is not None and r[3] == r[3] and r[3] > 0]
        stale = [x for x in stale if x[1] > x[2]]
        if stale:
            print("\u26a0\ufe0f  Separately, these streams are stale on arrival "
                  "(age p95 over one frame period):")
            for t, ap, tol in stale:
                print(f"   {t:<40} age p95={ap:.1f}ms > {tol:.1f}ms")
            print("   Alignment and staleness are different faults.")
            print("   A steady lag like this is compensable downstream if you resample on the timestamps.")

        if args.use == "recv":
            print("   NOTE: this verdict is meaningless under recv.")
            print("   The recorder stamps every topic in a tick with the same time, so zeros are inevitable.")
            print("   This mode was requested explicitly and is a control; drop --use recv for the real measurement.")
        else:
            print("   pub is the capture time the sensor itself reported.")
            print("   The median offset is the age of that value when the recorder sampled it.")
            print("   The slower the upstream source, the older it is.")
            print("   A systematic offset can be compensated afterwards; jitter cannot.")
            print("   Read age med rather than med |off| to judge staleness.")
            print("   med |off| matches to the nearest tick and therefore cannot see a lag of a whole period.")
            print("   Streams marked 'no timestamp' had none from their driver and fell back to the tick time.")
            print("   Their real sync cannot be judged.")
            if args.warmup > 0:
                print(f"   median/p95/max skip the first {args.warmup} point(s) of the reference timeline, the startup transient.")
                print("   'start off' is still the raw value and reports that delay on its own.")
                print("   Pass --warmup 0 to disable this.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
