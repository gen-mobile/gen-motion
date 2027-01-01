#!/usr/bin/env python3
"""Tests for gen-motion.

1. Every joint of the simulated body gets to both ends of its range and
   is never far behind, and a held joint stays where it is.
2. tools/motion_check.py against the body on a socket.
3. With --gen PATH (a checkout of github.com/gen-mobile/gen, kernel built,
   Lean on the PATH): gen's own tools/motion_check.py with this body.

    tests/run_tests.py [--gen ../gen]      (pip install mujoco)
"""

import argparse
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "source"))
import gen_motion_body as g  # noqa: E402

# Forces that are enough, in tenths of a newton metre (gen's table, docs/motion.md).
FORCE = {"neckFlexion": 100, "neckRotation": 60, "backFlexion": 600, "backRotation": 300, "ShoulderFlexion": 300,
         "ShoulderAbduction": 300, "ShoulderRotation": 120, "ElbowFlexion": 150, "ForearmRotation": 50,
         "WristFlexion": 40, "HandFlexion": 20, "HipFlexion": 600, "HipAbduction": 400, "KneeFlexion": 400,
         "AnkleFlexion": 150}


def go(body, name, to, force):
    """Turn a joint to `to` in 2 s; how far behind it was at worst, and where it ends."""
    start = body.drive(0, {})[0][name]
    worst = 0
    for n in range(1, 51):
        want = round(start + (to - start) * min(1, n / 40))
        body.last = time.monotonic()  # no pause between commands, however slow the machine
        now = body.drive(50, {name: [want, force]})[0][name]
        worst = max(worst, abs(now - want))
    return worst, now


def joints():
    failed = 0
    body = g.Body()
    for name, j in body.joints.items():
        kind = name.removeprefix("left").removeprefix("right")
        for end, inward in zip(body.model.jnt_range[j], (1, -1)):
            to = round(g.math.degrees(end) * 10) + inward * 100  # the range is 10 degrees wider than gen's
            worst, now = go(body, name, to, FORCE[kind])
            if worst > 150 or abs(now - to) > 30:
                print(f"FAIL {name} to {to / 10}: {worst / 10} behind, ends at {now / 10}")
                failed += 1
            body.step(2, {})
    held = g.Body("rightElbowFlexion")
    _, now = go(held, "rightElbowFlexion", 900, 150)
    if now > 100:
        print(f"FAIL the held elbow went to {now / 10}")
        failed += 1
    print(f"{'FAIL' if failed else 'ok  '} {len(body.joints)} joints reach both ends; a held one stays")
    return not failed


def protocol(tmp):
    sock = os.path.join(tmp, "body.sock")
    proc = subprocess.Popen([sys.executable, os.path.join(ROOT, "source", "gen_motion_body.py"), "--listen", sock],
                            stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            if os.path.exists(sock):
                break
            time.sleep(0.1)
        return subprocess.run([sys.executable, os.path.join(ROOT, "tools", "motion_check.py"), sock]).returncode == 0
    finally:
        proc.kill()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen", help="a gen checkout with the kernel built, for the end-to-end test")
    args = ap.parse_args()
    ok = joints()
    with tempfile.TemporaryDirectory() as tmp:
        ok = protocol(tmp) and ok
    if args.gen:
        ok = subprocess.run([sys.executable, "tools/motion_check.py", "--gen-motion", ROOT],
                            cwd=args.gen).returncode == 0 and ok
    print("all tests passed" if ok else "some tests FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
