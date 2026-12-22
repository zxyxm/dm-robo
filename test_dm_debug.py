"""Protocol-level six-motor simulator for regression tests (no physical bus)."""
import math
import struct
import unittest

from dm_debug import Joint, move
from dm_motor.control import DisableUnconfirmed, MotionStopped, UnsafeMotion, set_control_mode


class SimBus:
    def __init__(self, fail_axis=None):
        self.frames = []
        self.enabled = set()
        self.pos = dict.fromkeys(range(1, 7), 32768)
        self.fail_axis = fail_axis
        self.disabled = []

    def send(self, ident, payload):
        if ident == 0x7ff:
            axis, op = struct.unpack_from("<HB", payload)
            if op == 0x33:
                rid = payload[3]
                value = {10: 1, 21: 12.5, 22: 30., 23: 10.}[rid]
                reply = payload[:4] + struct.pack("<I" if rid == 10 else "<f", value)
                self.frames.append((0x10 + axis, reply))
                return
            assert op == 0xcc
        else:
            axis = ident
            if payload == b'\xff' * 7 + b'\xfc':
                self.enabled.add(axis)
            elif payload == b'\xff' * 7 + b'\xfd':
                self.enabled.discard(axis)
                self.disabled.append(axis)
            elif axis in self.enabled:
                if axis == self.fail_axis:
                    raise OSError("simulated link loss")
                self.pos[axis] = int.from_bytes(payload[:2], "big")
        response = bytes([axis | (16 if axis in self.enabled else 0)])
        response += self.pos[axis].to_bytes(2, "big") + bytes.fromhex("80 08 00 19 1a")
        self.frames.append((0x10 + axis, response))

    def recv(self, timeout):
        return self.frames.pop(0) if self.frames else None


class SixAxisTest(unittest.TestCase):
    def setUp(self):
        self.joints = [Joint(i, 16 + i) for i in range(1, 7)]

    def test_six_motor_jog(self):
        bus = SimBus()
        offsets = [math.radians(i / 10) for i in range(1, 7)]
        move(bus, self.joints, offsets)
        self.assertFalse(bus.enabled)
        for motor, offset in zip(self.joints, offsets):
            self.assertLess(abs(motor.status(bus)[1] - offset), .001)

    def test_partial_failure_disables_all(self):
        bus = SimBus(fail_axis=4)
        with self.assertRaises(OSError):
            move(bus, self.joints, [0.] * 6)
        self.assertEqual(sorted(bus.disabled), list(range(1, 7)))
        self.assertFalse(bus.enabled)

    def test_cancel_during_motion_disables_all(self):
        bus = SimBus()
        stopped = False

        def stop_after_sample(_feedback):
            nonlocal stopped
            stopped = True

        with self.assertRaises(MotionStopped):
            move(bus, self.joints, [0.] * 6, stop_after_sample,
                 stop_requested=lambda: stopped)
        self.assertEqual(sorted(bus.disabled), list(range(1, 7)))
        self.assertFalse(bus.enabled)

    def test_status_ignores_register_replies_and_short_frames(self):
        bus = SimBus()
        motor = self.joints[0]
        motor.probe(bus)
        bus.enabled.add(1)
        bus.frames.extend([(17, b""), (17, b"\x01")])
        for op in (0x33, 0x55, 0xaa):
            bus.frames.append((17, struct.pack("<HBBI", 1, op, 10, 1)))
        self.assertEqual(motor.status(bus)[0], 1)
        self.assertFalse(bus.frames)

    def test_lost_disable_with_stale_feedback_fails_closed(self):
        class LostDisableBus(SimBus):
            polls = 0
            dropped = False

            def send(self, ident, payload):
                if payload == b'\xff' * 7 + b'\xfd':
                    self.dropped = True
                    # Multiple old disabled samples were queued before the stop.
                    self.frames.extend([(17, bytes.fromhex("01 80 00 80 08 00 19 1a"))] * 2)
                    return
                if self.dropped and ident == 0x7ff and payload[2] == 0xcc:
                    self.polls += 1
                    if self.polls == 1:
                        self.frames.append((17, bytes.fromhex("01 80 00 80 08 00 19 1a")))
                        return
                    self.frames.append((17, struct.pack("<HBBI", 1, 0x33, 10, 1)))
                super().send(ident, payload)

        bus = LostDisableBus()
        with self.assertRaises(DisableUnconfirmed):
            move(bus, self.joints[:1], [0.], stop_requested=lambda: bool(bus.enabled))
        self.assertEqual(bus.enabled, {1})
        self.assertEqual(bus.polls, 3)

    def test_actual_travel_guard_all_modes(self):
        class OvershootBus(SimBus):
            def send(self, ident, payload):
                if ident == 0x7ff and payload[2:4] == b'\x33\x0a':
                    self.frames.append((17, payload[:4] + struct.pack("<I", mode)))
                    return
                if ident in (0x101, 0x201):
                    super().send(0x7ff, struct.pack("<HB5x", 1, 0xcc))
                else:
                    super().send(ident, payload)
                if tracking and ident != 0x7ff and 1 in self.enabled:
                    master, data = self.frames[-1]
                    pos = 32768 + round(math.radians(direction * 5.7) * 65535 / 25)
                    self.frames[-1] = master, data[:1] + pos.to_bytes(2, "big") + data[3:]

        for mode in (1, 2, 3):
            for direction in (-1, 1):
                with self.subTest(mode=mode, direction=direction):
                    bus = OvershootBus()
                    tracking = []
                    with self.assertRaisesRegex(UnsafeMotion, "5 degree travel"):
                        move(bus, self.joints[:1], [math.radians(direction * 5)], mode=mode,
                             on_sample=lambda feedback: tracking.append(feedback))
                    self.assertEqual(len(tracking), 1)
                    self.assertEqual(bus.disabled, [1])
                    self.assertFalse(bus.enabled)

    def test_runaway_during_hold_stops_before_trajectory(self):
        class RunawayBus(SimBus):
            def send(self, ident, payload):
                super().send(ident, payload)
                if ident in self.enabled and payload[-1] != 0xfc:
                    reply_id, reply = self.frames[-1]
                    self.frames[-1] = reply_id, reply[:3] + bytes.fromhex("10 08 00") + reply[6:]

        bus = RunawayBus()
        phases = []
        with self.assertRaisesRegex(UnsafeMotion, "overspeed"):
            move(bus, self.joints[:1], [math.radians(1)],
                 on_trace=lambda phase, *_: phases.append(phase))
        self.assertEqual(phases, ["precheck", "enable", "hold"])
        self.assertEqual(bus.disabled, [1])
        self.assertFalse(bus.enabled)

    def test_velocity_is_encoded_with_direction(self):
        motor = Joint(1, 17, (12.5, 30, 10))
        velocities = [int.from_bytes(motor.target(0., speed), "big") >> 36 & 0xfff
                      for speed in (-.1, 0., .1)]
        self.assertLess(velocities[0], velocities[1])
        self.assertLess(velocities[1], velocities[2])

    def test_switch_mode_and_route_single_axis_frames(self):
        class ModeBus(SimBus):
            mode = 1

            def __init__(self):
                super().__init__()
                self.commands = []

            def send(self, ident, payload):
                if ident == 0x7ff and payload[3] == 10:
                    if payload[2] == 0x55:
                        self.mode = struct.unpack_from("<I", payload, 4)[0]
                    elif payload[2] == 0x33:
                        self.frames.append((17, payload[:4] + struct.pack("<I", self.mode)))
                    return
                if ident in (0x101, 0x201):
                    self.commands.append((ident, payload))
                    if ident == 0x101 and 1 in self.enabled:
                        angle = struct.unpack_from("<f", payload)[0]
                        self.pos[1] = round((angle / 12.5 + 1) * 65535 / 2)
                    super().send(0x7ff, struct.pack("<HB5x", 1, 0xcc))
                    return
                super().send(ident, payload)

        motor = self.joints[0]
        bus = ModeBus()
        self.assertEqual(set_control_mode(bus, motor, 2), 2)
        move(bus, [motor], [math.radians(.2)], mode=2)
        self.assertTrue(bus.commands)
        self.assertTrue(all(ident == 0x101 for ident, _ in bus.commands))
        self.assertTrue(any(struct.unpack("<ff", data)[1] > 0 for _, data in bus.commands))
        self.assertEqual(set_control_mode(bus, motor, 3), 3)
        bus.commands.clear()
        move(bus, [motor], [-math.radians(.2)], mode=3)
        self.assertTrue(all(ident == 0x201 for ident, _ in bus.commands))
        self.assertTrue(any(struct.unpack("<f4x", data)[0] < 0 for _, data in bus.commands))
        self.assertFalse(bus.enabled)


if __name__ == "__main__":
    unittest.main()
