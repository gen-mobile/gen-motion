#!/usr/bin/env python3
"""Check a body against gen-motion/1 (gen's docs/motion.md).

Plays gen's side: hello, where the joints are, a slow movement of one joint,
letting go, silence, and bad requests. It moves the body: only ever run it
against a simulated one.

    tools/motion_check.py SOCKET [--joint rightElbowFlexion]
"""

import argparse
import json
import socket
import sys
import time

PROTOCOL = "gen-motion/1"


class Link:
    def __init__(self, path):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(5)
        s.connect(path)
        self.f, self.id = s.makefile("rwb"), 0

    def ask(self, **request):
        self.id += 1
        self.f.write(json.dumps({**request, "id": self.id}).encode() + b"\n")
        self.f.flush()
        reply = json.loads(self.f.readline())
        if reply.get("id") != self.id:
            raise ValueError(f"the reply to {self.id} has id {reply.get('id')}")
        return reply

    def drive(self, ms=0, **joints):
        return self.ask(type="drive", ms=ms, joints=joints)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("socket")
    ap.add_argument("--joint", default="rightElbowFlexion", help="one that hangs at 0 and can turn to 60 degrees")
    args = ap.parse_args()
    link, j, failed = Link(args.socket), args.joint, 0

    def check(what, ok, detail=""):
        nonlocal failed
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {what}" + ("" if ok else f" ({detail})"))

    hello = link.ask(type="hello", protocol=PROTOCOL)
    check("says hello", hello.get("type") == "hello" and hello.get("protocol") == PROTOCOL
          and isinstance(hello.get("source"), str), hello)
    check("refuses another protocol", link.ask(type="hello", protocol="gen-motion/0").get("type") == "error")

    at = link.drive()
    angles, parts = at.get("angles", {}), at.get("parts", [])
    check("says where its joints are, in whole tenths of a degree",
          at.get("type") == "body" and j in angles and all(type(a) is int for a in angles.values()), at)
    check("draws itself with at most 64 parts of 6 integers, within the picture",
          0 < len(parts) <= 64 and all(len(p) == 6 and all(type(n) is int for n in p) and p[4] > 0 and 0 <= p[5] <= 100
                                       and all(0 <= x <= 1600 for x in p[0:4:2]) and all(0 <= y <= 2000 for y in p[1:4:2])
                                       for p in parts), parts)

    worst = 0
    for n in range(1, 31):  # 60 degrees in 1.5 s
        now = link.drive(50, **{j: [n * 20, 150]})["angles"][j]
        worst = max(worst, abs(now - n * 20))
    check("follows a slow movement within 15 degrees", worst <= 150, worst)
    for _ in range(10):
        now = link.drive(50, **{j: [600, 150]})["angles"][j]
    check("arrives within 3 degrees", abs(now - 600) <= 30, now)

    weak = [link.drive(50, **{j: [900, 0]})["angles"][j] for _ in range(20)][-1]
    check("a force of 0 pulls nowhere", weak <= 610, weak)
    for n in range(1, 31):
        link.drive(50, **{j: [n * 20, 150]})
    time.sleep(1.5)
    fell = link.drive()["angles"][j]
    check("lets go by itself when no command comes", fell < 500, fell)

    for what, request in [("an unknown joint", {"type": "drive", "ms": 50, "joints": {"tail": [0, 10]}}),
                          ("no joints", {"type": "drive", "ms": 50}),
                          ("an unknown request", {"type": "dance"})]:
        check(f"answers {what} with an error", link.ask(**request).get("type") == "error")
    check("and still works", link.drive().get("type") == "body")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
