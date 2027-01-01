# gen-motion

Bodies for [gen](https://github.com/gen-mobile/gen) to move. A human body is
a machine with very many joints; gen has it as a device, with two device
Functions, `motion#move` and `motion#pose`.

So far there is one body here, and it is **simulated**: a person in a
physics engine. Nothing in this repository moves a real one.

![gen asks; the body waves; gen has let go](https://raw.githubusercontent.com/gen-mobile/gen/main/docs/images/motion.png)

![A wave, as gen's screen shows it](docs/images/wave.gif)

Three movements a model made from words alone ("I want to stretch", "touch
your nose with your right hand", "put both hands on your head"):

![A stretch, a hand to the nose, both hands on the head](docs/images/words.gif)

What gen may do to a body stays in gen, whatever body is on the link: the
user's permission, each joint's limits of range, speed and force with their
Lean proofs, and stopping at a touch or when the body resists. This
repository holds what is on the other end, speaking `gen-motion/1`. Both are
described in gen's
[docs/motion.md](https://github.com/gen-mobile/gen/blob/main/docs/motion.md).

## What is here

| Path | What it is |
| --- | --- |
| `source/gen_motion_body.py` | A person of 1.7 m and 70 kg with 26 joints, in [MuJoCo](https://mujoco.org). Limbs have mass and fall when let go; the pelvis is held in place, so it cannot fall, walk or squat |
| `tools/motion_check.py` | Plays gen against a body and checks every answer: follows a slow movement, lets go when told and when nothing comes, errors for bad requests. For simulated bodies only |
| `tests/run_tests.py` | Every joint to both ends of its range, `motion_check.py`, and with `--gen PATH`, gen on QEMU moving this body |

## Running it

```sh
pip install mujoco
source/gen_motion_body.py --listen /tmp/body.sock
# in gen, kernel built and Lean on the PATH:
tools/qemu.py --model fake --body /tmp/body.sock --interactive
```

Type 手を振って (wave), allow it on gen's prompt, and the body waves on gen's
screen. `--hold rightElbowFlexion` holds that joint, as a hand on the arm
would: gen then lets go.

## A body of another kind

Anything that speaks `gen-motion/1` can be on the link. Something that acts
on a real person (muscle stimulation, an exoskeleton) needs limits and a
stop in its own hardware that do not depend on gen or on this protocol, and
numbers from people qualified to set them. gen's table of limits was picked
by hand for the simulation.

## License

Apache License 2.0, as gen. MuJoCo is not part of this repository.
