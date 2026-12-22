"""Damiao CAN transport, feedback decoding and MIT relative motion."""
from dataclasses import dataclass
import math
import struct
import time


PARAMETERS = dict(enumerate("""
UV_Value KT_Value OT_Value OC_Value ACC DEC MAX_SPD MST_ID ESC_ID TIMEOUT
CTRL_MODE Damp Inertia hw_ver sw_ver SN NPP Rs LS Flux Gr PMAX VMAX TMAX
I_BW KP_ASR KI_ASR KP_APR KI_APR OV_Value GREF Deta V_BW IQ_c1
VL_c1 can_br sub_ver
""".split()))
PARAMETERS.update({50: "u_off", 51: "v_off", 52: "k1", 53: "k2", 54: "m_off",
                   55: "dir", 80: "p_m", 81: "xout"})
INTEGER_PARAMETERS = {*range(7, 11), *range(13, 17), 35, 36}
CONTROL_MODES = {1: "MIT", 2: "位置速度", 3: "速度"}
MAX_TRAVEL = math.radians(5)
# Some models share factory limits, and the limits can be edited on the drive.
FACTORY_LIMITS = {
    (12.5, 30, 10): "DM4310", (12.5, 50, 10): "DM4310-48V",
    (12.5, 10, 28): "DM4340 / DM4340-48V", (12.5, 45, 20): "DM6006",
    (12.5, 45, 40): "DM8006", (12.5, 45, 54): "DM8009",
    (12.5, 25, 200): "DM10010L", (12.5, 20, 200): "DM10010",
    (12.5, 280, 1): "DMH3510", (12.5, 45, 6): "DMG6215",
    (12.5, 90, 4): "DMH6220", (12.5, 45, 18): "DMJH11",
    (12.566, 20, 120): "DM6248P", (12.566, 50, 5): "DM3507",
}


def model_candidate(limits):
    if len(limits) != 3:
        return None
    for defaults, name in FACTORY_LIMITS.items():
        if all(math.isclose(value, default, abs_tol=.001)
               for value, default in zip(limits, defaults)):
            return name
    return None


class U2Can:
    """Damiao U2CAN serial protocol (classic CAN, eight-byte payloads)."""
    def __init__(self, channel, baud):
        import serial
        self.port = serial.Serial(channel, baud, timeout=0.005, write_timeout=0.1)
        self.buf = bytearray()
        self.port.reset_input_buffer()

    def send(self, ident, data):
        frame = bytearray.fromhex("55 aa 1e 03 01 00 00 00 0a 00 00 00 00 00 00 00 00 00 08 00 00")
        frame.extend(data + b'\0')
        struct.pack_into("<I", frame, 13, ident)
        self.port.write(frame)

    def recv(self, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            while len(self.buf) >= 16:
                if self.buf[0] != 0xaa or self.buf[15] != 0x55:
                    del self.buf[0]
                    continue
                packet = self.buf[:16]
                del self.buf[:16]
                if packet[1] == 0x11:
                    return int.from_bytes(packet[3:7], "little"), bytes(packet[7:15])
            self.buf.extend(self.port.read(min(1024, self.port.in_waiting or 1)))
        return None

    def close(self):
        self.port.close()


class CanBus:
    def __init__(self, interface, channel, bitrate):
        import can
        self.can = can
        self.bus = can.Bus(interface=interface, channel=channel, bitrate=bitrate)

    def send(self, ident, data):
        self.bus.send(self.can.Message(arbitration_id=ident, data=data, is_extended_id=False), timeout=0.1)

    def recv(self, timeout):
        msg = self.bus.recv(timeout)
        if msg and not (msg.is_extended_id or msg.is_error_frame or msg.is_remote_frame) and msg.dlc == 8:
            return msg.arbitration_id, bytes(msg.data)
        return None

    def close(self):
        self.bus.shutdown()


@dataclass
class Joint:
    slave: int
    master: int
    limits: tuple = ()

    def exchange(self, bus, txid, data, match):
        bus.send(txid, data)
        deadline = time.monotonic() + 0.15
        while (remaining := deadline - time.monotonic()) > 0:
            msg = bus.recv(remaining)
            if msg and msg[0] == self.master and len(msg[1]) == 8 and match(msg[1]):
                return msg[1]
        raise TimeoutError(f"CAN 0x{self.slave:03X}: feedback timeout")

    def parameter(self, bus, rid):
        prefix = struct.pack("<HBB", self.slave, 0x33, rid)
        reply = self.exchange(bus, 0x7ff, prefix + bytes(4), lambda d: d.startswith(prefix))
        return struct.unpack_from("<I" if rid in INTEGER_PARAMETERS else "<f", reply, 4)[0]

    def probe(self, bus):
        self.limits = tuple(self.parameter(bus, rid) for rid in (21, 22, 23))
        if not all(math.isfinite(x) and x > 0 for x in self.limits):
            raise ValueError(f"Invalid MIT ranges: {self.limits}")

    def _is_status(self, data):
        # Register replies use the same Master ID and start with the slave ID.
        # Reject ambiguous frames even if the low nibble matches this joint.
        if data[:2] == self.slave.to_bytes(2, "little") and data[2] in (0x33, 0x55, 0xaa):
            return False
        return data[0] & 15 == self.slave & 15

    def status(self, bus, command=None, *, offset=0):
        txid = self.slave + offset
        if command is None:
            txid = 0x7ff
            command = struct.pack("<HB5x", self.slave, 0xcc)
        d = self.exchange(bus, txid, command, self._is_status)
        raw = (int.from_bytes(d[1:3], "big"), d[3] << 4 | d[4] >> 4, (d[4] & 15) << 8 | d[5])
        p, v, t = [(2 * n / top - 1) * limit for n, top, limit in zip(raw, (65535, 4095, 4095), self.limits)]
        return d[0] >> 4, p, v, t, d[6], d[7]

    def target(self, angle, velocity=0., *, kp=3., kd=.15, mode=1):
        pmax, vmax, _ = self.limits
        if not -pmax <= angle <= pmax:
            raise ValueError("Target exceeds motor PMAX")
        if not -vmax <= velocity <= vmax:
            raise ValueError("Target exceeds motor VMAX")
        if mode == 2:
            return struct.pack("<ff", angle, abs(velocity))
        if mode == 3:
            return struct.pack("<f4x", velocity)
        pos = round((angle / pmax + 1) * 65535 / 2)
        vel = round((velocity / vmax + 1) * 4095 / 2)
        kp, kd, tau = round(kp / 500 * 4095), round(kd / 5 * 4095), 2048
        return ((pos << 48) | (vel << 36) | (kp << 24) | (kd << 12) | tau).to_bytes(8, "big")


class MotionStopped(RuntimeError):
    pass


def set_control_mode(bus, motor, mode):
    if mode not in CONTROL_MODES:
        raise ValueError("Unsupported control mode")
    motor.probe(bus)
    if motor.status(bus)[0] != 0:
        raise ValueError("Motor must be disabled and fault-free")
    if motor.parameter(bus, 10) != mode:
        bus.send(0x7ff, struct.pack("<HBBI", motor.slave, 0x55, 10, mode))
        for _ in range(3):
            try:
                if motor.parameter(bus, 10) == mode:
                    return mode
            except TimeoutError:
                pass
        raise RuntimeError("Control mode write could not be verified")
    return mode


def set_motor_ids(bus, motor, slave, master):
    """Write IDs to a disabled drive, save to flash and verify at the new IDs."""
    if not (0 < slave < 0x7ff and 0 <= master < 0x7ff and slave != master):
        raise ValueError("Invalid CAN IDs")
    motor.probe(bus)
    if motor.status(bus)[0] != 0:
        raise ValueError("Motor must be disabled and fault-free")
    if (motor.parameter(bus, 8), motor.parameter(bus, 7)) != (motor.slave, motor.master):
        raise RuntimeError("Current drive IDs do not match the configured IDs")
    current = motor
    for rid, value in ((7, master), (8, slave)):
        old = current.master if rid == 7 else current.slave
        if old == value:
            continue
        bus.send(0x7ff, struct.pack("<HBBI", current.slave, 0x55, rid, value))
        updated = Joint(current.slave if rid == 7 else value,
                        value if rid == 7 else current.master, motor.limits)
        try:
            actual = updated.parameter(bus, rid)
        except TimeoutError:
            # Some drives keep using the old address until the save.
            actual = current.parameter(bus, rid)
        else:
            current = updated
        if actual != value:
            raise RuntimeError(f"CAN ID register {rid}: expected {value}, read {actual}")
    bus.send(0x7ff, struct.pack("<HB5x", current.slave, 0xaa))
    time.sleep(.1)
    updated = Joint(slave, master, motor.limits)
    if (updated.parameter(bus, 8), updated.parameter(bus, 7)) != (slave, master):
        raise RuntimeError("CAN ID readback mismatch after save")
    if updated.status(bus)[0] != 0:
        raise RuntimeError("Motor state changed during CAN ID setup")
    return updated


class DisableUnconfirmed(RuntimeError):
    pass


def _disable_and_verify(bus, owned):
    failures = []
    # Send all stop commands before waiting for any one axis.
    for motor in reversed(owned):
        try:
            bus.send(motor.slave, b'\xff' * 7 + b'\xfd')
        except Exception as exc:
            failures.append(f"0x{motor.slave:X}: {exc}")

    # The protocol has no transaction ID. Discard queued replies (including
    # disable acknowledgements) before requesting independent status samples.
    try:
        deadline = time.monotonic() + .05
        while bus.recv(.002) is not None:
            if time.monotonic() >= deadline:
                raise TimeoutError("CAN receive queue did not clear")
    except Exception as exc:
        failures.append(str(exc))

    for motor in owned:
        consecutive = 0
        try:
            for _ in range(3):
                try:
                    disabled = motor.status(bus)[0] == 0
                except TimeoutError:
                    disabled = False
                consecutive = consecutive + 1 if disabled else 0
                if consecutive == 2:
                    break
            else:
                failures.append(f"0x{motor.slave:X}: no two consecutive disabled readings")
        except Exception as exc:
            failures.append(f"0x{motor.slave:X}: {exc}")
    if failures:
        raise DisableUnconfirmed("Disable unconfirmed: " + ", ".join(failures))


@dataclass(frozen=True)
class MotionProfile:
    distance: float
    speed: float
    acceleration: float

    @property
    def peak(self):
        return min(self.speed, math.sqrt(self.distance * self.acceleration))

    @property
    def rise(self):
        return self.peak / self.acceleration

    @property
    def duration(self):
        return self.rise + self.distance / self.peak if self.peak else 0.

    def fraction(self, elapsed):
        if elapsed >= self.duration:
            return 1.
        if elapsed < self.rise:
            return .5 * self.acceleration * elapsed**2 / self.distance
        remaining = self.duration - elapsed
        if remaining < self.rise:
            return 1. - .5 * self.acceleration * remaining**2 / self.distance
        return self.peak * (elapsed - .5 * self.rise) / self.distance

    def velocity(self, elapsed):
        return max(0., min(self.peak, self.acceleration * elapsed,
                           self.acceleration * (self.duration - elapsed)))


class UnsafeMotion(RuntimeError):
    pass


def move(bus, joints, offsets, on_sample=None, *, stop_requested=None, on_state=None,
         speed=math.radians(3), acceleration=math.radians(10), absolute=False, on_trace=None,
         mode=1, kp=3., kd=.15):
    """Move by relative offsets in radians and return final target/position pairs."""

    def check_stop():
        if stop_requested is not None and stop_requested():
            raise MotionStopped("Motion stopped")

    joints, offsets = list(joints), list(offsets)
    if not joints or len(joints) != len(offsets):
        raise ValueError("Each motor requires one relative offset")
    if mode not in CONTROL_MODES or (mode != 1 and len(joints) != 1) or (mode == 3 and absolute):
        raise ValueError("Unsupported mode for this move")
    if not (0 <= kp <= 500 and 0 <= kd <= 5):
        raise ValueError("Invalid MIT gains")
    if not all(math.isfinite(v) for v in offsets):
        raise ValueError("Invalid target angle")
    if not all(math.isfinite(v) and v > 0 for v in (speed, acceleration)):
        raise ValueError("Speed and acceleration must be positive")
    initial = []
    owned = []
    command_offset = (mode - 1) * 0x100

    def command(motor, position, velocity=0.):
        return motor.status(bus, motor.target(position, velocity, kp=kp, kd=kd, mode=mode),
                            offset=command_offset)

    def verify_speed(motor, state, allowed):
        quantum = 2 * motor.limits[1] / 4095
        margin = max(math.radians(3), 2 * quantum)
        if abs(state[2]) > allowed + margin:
            raise UnsafeMotion(f"0x{motor.slave:X}: overspeed {math.degrees(state[2]):+.2f} deg/s "
                               f"(planned limit {math.degrees(allowed):.2f} deg/s)")

    try:
        for motor in joints:
            check_stop()
            if motor.slave + command_offset >= 0x7ff:
                raise ValueError("Motor ID and mode offset exceed standard CAN range")
            motor.probe(bus)
            actual_mode = motor.parameter(bus, 10)
            if actual_mode != mode:
                raise ValueError(f"0x{motor.slave:X}: expected mode {mode}, read {actual_mode}")
            state = motor.status(bus)
            if on_trace is not None:
                on_trace("precheck", motor.slave, None, state)
            if state[0] != 0:
                raise ValueError(f"0x{motor.slave:X}: start disabled and fault-free (status {state[0]:X})")
            initial.append(state[1])
        if absolute:
            offsets = [target - pos for target, pos in zip(offsets, initial)]
        if any(abs(delta) > MAX_TRAVEL for delta in offsets):
            raise ValueError("Travel limited to 5 degrees per command")
        profile = MotionProfile(max(map(abs, offsets)), speed, acceleration)
        for motor, pos, delta in zip(joints, initial, offsets):
            axis_peak = profile.peak * abs(delta) / profile.distance if profile.distance else 0.
            motor.target(pos + delta, axis_peak, mode=mode)
        for motor, pos in zip(joints, initial):
            check_stop()
            owned.append(motor)
            command(motor, pos)
            check_stop()
            state = motor.status(bus, b'\xff' * 7 + b'\xfc')
            if on_trace is not None:
                on_trace("enable", motor.slave, pos, state)
            if state[0] != 1:
                raise UnsafeMotion(f"0x{motor.slave:X}: enable not confirmed (status 0x{state[0]:X})")
            verify_speed(motor, state, 0.)
            if abs(state[1] - pos) > math.radians(1):
                raise UnsafeMotion(f"0x{motor.slave:X}: position shifted during enable "
                                   f"({math.degrees(state[1] - pos):+.2f} deg)")

        hold_until = time.perf_counter() + .1
        while time.perf_counter() < hold_until:
            for motor, pos in zip(joints, initial):
                check_stop()
                state = command(motor, pos)
                if on_trace is not None:
                    on_trace("hold", motor.slave, pos, state)
                if state[0] != 1 or abs(state[1] - pos) > math.radians(1):
                    raise UnsafeMotion(f"0x{motor.slave:X}: position hold failed after enable "
                                       f"(status 0x{state[0]:X}, drift {math.degrees(state[1] - pos):+.2f} deg)")
                verify_speed(motor, state, 0.)
            time.sleep(.01)

        start = time.perf_counter()
        while True:
            elapsed = time.perf_counter() - start
            fraction = profile.fraction(elapsed)
            velocity = profile.velocity(elapsed)
            feedback = {}
            for motor, pos, delta in zip(joints, initial, offsets):
                check_stop()
                target = pos + fraction * delta
                target_speed = velocity * delta / profile.distance if profile.distance else 0.
                if mode == 2:
                    # Permit a slow final correction after the profile reaches zero speed.
                    target_speed = max(abs(target_speed), min(profile.peak, math.radians(1)))
                state = command(motor, target, target_speed)
                if on_trace is not None:
                    on_trace("track", motor.slave, target, state)
                if state[0] != 1:
                    raise RuntimeError(f"0x{motor.slave:X}: drive status 0x{state[0]:X}, expected enabled")
                error = math.degrees(state[1] - target)
                travel = state[1] - pos
                if abs(travel) > MAX_TRAVEL:
                    raise UnsafeMotion(f"0x{motor.slave:X}: exceeded 5 degree travel "
                                       f"({math.degrees(travel):+.2f} deg)")
                if mode != 3 and abs(error) > 8:
                    raise UnsafeMotion(f"0x{motor.slave:X}: tracking error {error:+.2f} deg "
                                       f"(target {math.degrees(target):.2f}, actual {math.degrees(state[1]):.2f})")
                verify_speed(motor, state, speed)
                feedback[motor.slave] = state[1]
                if on_state is not None:
                    on_state(motor.slave, state)
            if on_sample is not None:
                on_sample(feedback)
            if elapsed >= profile.duration + .5:
                for motor, pos, delta in zip(joints, initial, offsets):
                    error = abs(feedback[motor.slave] - pos - delta)
                    tolerance = max(math.radians(.2), 2 * motor.limits[0] / 65535)
                    if mode != 3 and error > tolerance:
                        raise RuntimeError(f"0x{motor.slave:X}: target not reached "
                                           f"(final error {math.degrees(error):.2f} deg)")
                return {motor.slave: (pos + delta, feedback[motor.slave])
                        for motor, pos, delta in zip(joints, initial, offsets)}
            time.sleep(.015)
    finally:
        if owned:
            _disable_and_verify(bus, owned)
