"""Six-axis Damiao commissioning CLI. Commands are relative to live motor angles."""
import argparse
from contextlib import closing
import math
import sys
import time

from dm_motor.control import CanBus, Joint, U2Can, move


def display(index, state):
    code, pos, vel, torque, mos, rotor = state
    print(f"J{index} status=0x{code:X}  {math.degrees(pos):8.2f} deg  {vel:7.2f} rad/s  "
          f"{torque:7.2f} Nm  MOS={mos} C rotor={rotor} C")


def ids(value):
    try:
        values = [int(v, 0) for v in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected six comma-separated CAN IDs") from exc
    if len(values) != 6 or len(set(values)) != 6 or not all(0 < v < 0x7ff for v in values):
        raise argparse.ArgumentTypeError("expected six distinct nonzero standard IDs below 0x7ff")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", choices=["u2can", "pcan", "socketcan"], default="u2can")
    parser.add_argument("--channel", required=True)
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--bitrate", type=int, default=1000000)
    parser.add_argument("--ids", type=ids, default=list(range(1, 7)))
    parser.add_argument("--masters", type=ids, default=list(range(0x11, 0x17)))
    cmds = parser.add_subparsers(dest="cmd", required=True)
    watch = cmds.add_parser("monitor")
    watch.add_argument("--once", action="store_true")
    jog = cmds.add_parser("jog")
    jog.add_argument("axis", type=int, choices=range(1, 7))
    jog.add_argument("degrees", type=float)
    group = cmds.add_parser("move6")
    group.add_argument("degrees", type=float, nargs=6)
    args = parser.parse_args()
    if set(args.ids) & set(args.masters):
        parser.error("command and feedback IDs must not overlap")
    joints = [Joint(s, m) for s, m in zip(args.ids, args.masters)]
    offsets = []
    if args.cmd != "monitor":
        offsets = args.degrees if args.cmd == "move6" else [args.degrees]
        if not all(math.isfinite(v) and abs(v) <= 5 for v in offsets):
            parser.error("relative motion limited to +/-5 degrees per command")
        if args.cmd == "jog":
            joints = [joints[args.axis - 1]]
    link = U2Can(args.channel, args.baud) if args.interface == "u2can" else CanBus(args.interface, args.channel, args.bitrate)
    with closing(link) as bus:
        if offsets:
            results = move(bus, joints, list(map(math.radians, offsets)))
            for slave, (target, measured) in results.items():
                print(f"0x{slave:X}: target={math.degrees(target):.2f} measured={math.degrees(measured):.2f} deg")
            return
        while True:
            for i, motor in enumerate(joints, 1):
                try:
                    if not motor.limits:
                        motor.probe(bus)
                    display(i, motor.status(bus))
                except TimeoutError as exc:
                    motor.limits = ()
                    print(f"J{i} OFFLINE: {exc}", file=sys.stderr)
            if args.once:
                return
            time.sleep(.15)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        sys.exit(str(exc))
