#!/usr/bin/env python3
"""A simulated human body for gen to move, over gen-motion/1.

A person of 1.7 m and 70 kg with 26 joints, in the MuJoCo physics engine
(`pip install mujoco`): limbs have mass and fall when let go, the back and
the neck hold themselves up, and arms collide with the body. The pelvis is
held in place, so the body cannot fall over: a real person keeps their own
balance, and gen does not try to.

    source/gen_motion_body.py --listen SOCKET    listen on a Unix socket
    tools/qemu.py --body SOCKET ...              and give gen that body (in gen)

gen's commands drive the joints the way muscles would: a pull toward the
angle asked for, never stronger than the force gen allows with it. With no
command for 300 ms every joint is let go. --hold JOINT holds one where it
is, as a hand on the arm would.
"""

import argparse
import json
import math
import os
import socket
import sys
import time

import mujoco
import numpy as np

PROTOCOL = "gen-motion/1"
TIMESTEP = 0.002
WATCHDOG = 0.3  # seconds without a command before the body is let go
LONGEST_REST = 3.0  # seconds simulated at most for a pause between commands
# Seen from the front, a little from the body's right and from above.
AZIMUTH, ELEVATION = math.radians(-28), math.radians(8)
SCALE, CENTRE, FLOOR = 880, 800, 1940  # units per metre, and where the body stands


def joint(name, axis, low, high, stiffness=0.0, damping=0.5):
    # The body's own range is a little wider than the one gen uses.
    return (f'<joint name="{name}" axis="{axis}" range="{low - 10} {high + 10}" '
            f'stiffness="{stiffness}" damping="{damping}"/>')


def capsule(name, start, end, radius, mass):
    points = " ".join(str(v) for v in (*start, *end))
    return f'<geom name="{name}" type="capsule" fromto="{points}" size="{radius}" mass="{mass}"/>'


def arm(side, s):
    """s is 1 on the left, -1 on the right (y points left, x forward)."""
    return f"""
    <body name="{side}Arm" pos="0 {s * 0.20} 0.40">
      {joint(side + "ShoulderFlexion", "0 -1 0", -40, 170, damping=1.5)}
      {joint(side + "ShoulderAbduction", f"{s} 0 0", 0, 160, damping=1.5)}
      {joint(side + "ShoulderRotation", f"0 0 {-s}", -80, 70, 1, 0.5)}
      {capsule(side + "UpperArm", (0, 0, 0), (0, 0, -0.27), 0.045, 2.0)}
      <body name="{side}Forearm" pos="0 0 -0.29">
        {joint(side + "ElbowFlexion", "0 -1 0", 0, 140, damping=0.6)}
        {joint(side + "ForearmRotation", f"0 0 {-s}", -70, 70, 0.5, 0.2)}
        {capsule(side + "Forearm", (0, 0, 0), (0, 0, -0.23), 0.036, 1.1)}
        <body name="{side}Hand" pos="0 0 -0.26">
          {joint(side + "WristFlexion", f"{-s} 0 0", -50, 60, 0.3, 0.1)}
          {capsule(side + "Palm", (0.02, 0, -0.03), (-0.02, 0, -0.06), 0.028, 0.3)}
          <body name="{side}Fingers" pos="0 0 -0.085">
            {joint(side + "HandFlexion", f"{-s} 0 0", 0, 80, 0.2, 0.05)}
            {capsule(side + "Fingers", (0, 0, 0), (0, 0, -0.07), 0.02, 0.12)}
          </body>
        </body>
      </body>
    </body>"""


def leg(side, s):
    return f"""
    <body name="{side}Leg" pos="0 {s * 0.09} -0.04">
      {joint(side + "HipFlexion", "0 -1 0", -15, 100, 5, 3)}
      {joint(side + "HipAbduction", f"{s} 0 0", -10, 40, 10, 3)}
      {capsule(side + "Thigh", (0, 0, -0.04), (0, 0, -0.38), 0.07, 7.5)}
      <body name="{side}Shank" pos="0 0 -0.42">
        {joint(side + "KneeFlexion", "0 1 0", 0, 120, 1, 2)}
        {capsule(side + "Shank", (0, 0, 0), (0, 0, -0.36), 0.05, 3.3)}
        <body name="{side}Foot" pos="0 0 -0.40">
          {joint(side + "AnkleFlexion", "0 -1 0", -30, 15, 5, 0.5)}
          {capsule(side + "Foot", (-0.04, 0, -0.03), (0.16, 0, -0.03), 0.035, 1.0)}
        </body>
      </body>
    </body>"""


# Parts next to each other overlap at the joint and must not collide.
APART = [("torso", "head"), ("pelvis", "torso"), ("pelvis", "leftLeg"), ("pelvis", "rightLeg"),
         ("torso", "leftArm"), ("torso", "rightArm"), ("torso", "leftLeg"), ("torso", "rightLeg"),
         ("leftLeg", "rightLeg"), *((f"{s}Forearm", f"{s}Fingers") for s in ("left", "right"))]
MODEL = f"""
<mujoco model="body">
  <compiler angle="degree"/>
  <option timestep="{TIMESTEP}" integrator="implicitfast"/>
  <default><joint type="hinge" limited="true" armature="0.01"/></default>
  <worldbody>
    <body name="pelvis" pos="0 0 0.93">
      {capsule("Pelvis", (0, -0.07, 0), (0, 0.07, 0), 0.10, 9)}
      <body name="torso" pos="0 0 0.10">
        {joint("backFlexion", "0 1 0", -15, 50, 160, 15)}
        {joint("backRotation", "0 0 1", -30, 30, 40, 5)}
        {capsule("Belly", (0, -0.05, 0.08), (0, 0.05, 0.08), 0.105, 12)}
        {capsule("Chest", (0, -0.08, 0.29), (0, 0.08, 0.29), 0.12, 15)}
        {capsule("Shoulders", (0, -0.17, 0.39), (0, 0.17, 0.39), 0.05, 1)}
        <body name="head" pos="0 0 0.45">
          {joint("neckFlexion", "0 1 0", -40, 40, 15, 1)}
          {joint("neckRotation", "0 0 1", -60, 60, 2, 0.5)}
          {capsule("Neck", (0, 0, 0), (0, 0, 0.06), 0.05, 1)}
          {capsule("Head", (0.01, 0, 0.14), (0.01, 0, 0.20), 0.09, 4)}
          {capsule("Nose", (0.10, 0, 0.155), (0.115, 0, 0.145), 0.015, 0.01)}
        </body>
        {arm("left", 1)}
        {arm("right", -1)}
      </body>
      {leg("left", 1)}
      {leg("right", -1)}
    </body>
  </worldbody>
  <contact>{"".join(f'<exclude body1="{a}" body2="{b}"/>' for a, b in APART)}</contact>
</mujoco>"""


class Body:
    name = "gen_motion_body (MuJoCo)"

    def __init__(self, hold=None):
        self.model = mujoco.MjModel.from_xml_string(MODEL)
        self.data = mujoco.MjData(self.model)
        self.joints = {self.model.joint(i).name: i for i in range(self.model.njnt)}
        if hold and hold not in self.joints:
            sys.exit(f"no joint {hold}; there are: {', '.join(self.joints)}")
        self.hold = None
        self.target = {}  # joint index: the angle it was last asked for, in radians
        self.step(1.0, {})  # come to rest
        if hold:
            self.hold = (self.joints[hold], self.data.qpos[self.joints[hold]])
        self.last = time.monotonic()

    def step(self, seconds, commands):
        """Simulate. `commands`: joint index -> (radians, newton metres)."""
        m, d = self.model, self.data
        steps = round(seconds / TIMESTEP)
        start = {j: self.target.get(j, d.qpos[j]) for j in commands}
        inertia = np.zeros((m.nv, m.nv))
        for n in range(steps):
            d.qfrc_applied[:] = 0
            if commands and n % 10 == 0:
                mujoco.mj_fullM(m, d, inertia)
            for j, (angle, force) in commands.items():
                # Commands come every 50 ms; the pull moves on smoothly.
                goal = start[j] + (angle - start[j]) * (n + 1) / steps
                stiff = force * 8  # all of its force at 7 degrees off
                damp = 2 * math.sqrt(stiff * inertia[j, j])
                pull = stiff * (goal - d.qpos[j]) - damp * d.qvel[j]
                carry = d.qfrc_bias[j] - d.qfrc_spring[j]  # its weight, and the body's own tone
                d.qfrc_applied[j] = np.clip(pull + carry, -force, force)
            if self.hold:
                j, at = self.hold
                d.qfrc_applied[j] += 300 * (at - d.qpos[j]) - 5 * d.qvel[j]
            mujoco.mj_step(m, d)
        self.target = {j: angle for j, (angle, _) in commands.items()}

    def drive(self, ms, joints):
        commands = {}
        for name, (angle, force) in joints.items():
            if name not in self.joints:
                raise ValueError(f"no joint {name}")
            commands[self.joints[name]] = (math.radians(angle / 10), max(0, force) / 10)
        now = time.monotonic()
        if (rest := now - self.last) > WATCHDOG or not commands:
            self.step(min(rest, LONGEST_REST), {})
        self.last = now
        if not 0 <= ms <= 1000:
            raise ValueError("ms is 0 to 1000")
        if ms:
            self.step(ms / 1000, commands)
        angles = {name: round(math.degrees(self.data.qpos[j]) * 10) for name, j in self.joints.items()}
        return angles, self.parts()

    def points(self):
        """Where parts of the body are: millimetres forward, left and up from
        the floor between the feet."""
        d = self.data
        mujoco.mj_kinematics(self.model, d)

        def end(geom):  # a capsule's far tip: its axis runs from there to where it starts
            g = self.model.geom(geom).id
            radius, half = self.model.geom_size[g][:2]
            return d.geom_xpos[g] - d.geom_xmat[g].reshape(3, 3)[:, 2] * (half + radius)

        at = {"nose": end("Nose"), "headTop": end("Head"), "chest": d.geom("Chest").xpos + d.body("torso").xmat.reshape(3, 3)[:, 0] * 0.12}
        for side in ("left", "right"):
            for name, body in (("Shoulder", "Arm"), ("Elbow", "Forearm"), ("Wrist", "Hand"), ("Hip", "Leg"),
                               ("Knee", "Shank"), ("Ankle", "Foot")):
                at[side + name] = d.body(side + body).xpos
            at[side + "Fingertips"] = end(side + "Fingers")
            at[side + "Toes"] = end(side + "Foot")
        return {name: [round(v * 1000) for v in p] for name, p in at.items()}

    def parts(self):
        """Every capsule as seen from in front, the farthest first."""
        d, m = self.data, self.model
        mujoco.mj_kinematics(m, d)
        seen = []
        ca, sa, ce, se = math.cos(AZIMUTH), math.sin(AZIMUTH), math.cos(ELEVATION), math.sin(ELEVATION)
        for g in range(m.ngeom):
            radius, half = m.geom_size[g][:2]
            along = d.geom_xmat[g].reshape(3, 3)[:, 2] * half
            ends, near = [], 0
            for x, y, z in (d.geom_xpos[g] - along, d.geom_xpos[g] + along):
                x, y = x * ca + y * sa, y * ca - x * sa  # turn the body; x is toward the viewer
                ends += [round(CENTRE + y * SCALE), round(FLOOR - (z * ce - x * se) * SCALE)]
                near += (x * ce + z * se) / 2
            seen.append((near, [*ends, round(radius * SCALE), round(min(max(60 + near * 90, 20), 100))]))
        return [part for _, part in sorted(seen, key=lambda s: s[0])]


def reply_to(request, body):
    kind, base = request.get("type"), {"id": request.get("id")}
    if kind == "hello":
        if request.get("protocol") != PROTOCOL:
            return {**base, "type": "error", "error": f"speaks {PROTOCOL} only"}
        return {**base, "type": "hello", "protocol": PROTOCOL, "source": body.name}
    if kind == "drive":
        try:
            angles, parts = body.drive(int(request["ms"]), request["joints"])
        except (AttributeError, KeyError, TypeError, ValueError) as e:
            return {**base, "type": "error", "error": str(e)}
        return {**base, "type": "body", "angles": angles, "parts": parts, "points": body.points()}
    return {**base, "type": "error", "error": f"unknown request type {kind!r}"}


def serve(conn, body, record=None):
    buf = b""
    with conn:
        while chunk := conn.recv(65536):
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                try:
                    request = json.loads(line)
                except ValueError:
                    continue  # a terminal's noise
                if not isinstance(request, dict):
                    continue
                reply = reply_to(request, body)
                if record:
                    record.write(json.dumps({"request": request, "angles": reply.get("angles")}) + "\n")
                    record.flush()
                conn.sendall(json.dumps(reply, separators=(",", ":")).encode() + b"\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--listen", required=True, metavar="PATH", help="the Unix socket gen's QEMU connects to")
    ap.add_argument("--hold", metavar="JOINT", help="hold this joint where it is")
    ap.add_argument("--record", type=argparse.FileType("w"), metavar="FILE",
                    help="write every command and the angles it led to, a line of JSON each")
    args = ap.parse_args()
    body = Body(args.hold)
    if os.path.exists(args.listen):
        os.unlink(args.listen)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(args.listen)
    srv.listen(1)
    print(f"gen_motion_body: a body is on {args.listen}", file=sys.stderr, flush=True)
    while True:  # gen may restart
        conn, _ = srv.accept()
        try:
            serve(conn, body, args.record)
        except ConnectionError:
            pass


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
