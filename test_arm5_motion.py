import unittest
from threading import Event
from unittest.mock import patch

import numpy as np

from arm5_motion import ACCEL, SPEED, motion_frames, scan_transition
from arm5_force import ProbeControl
from arm5_scan import ROOT, Workspace, load_model, surface_runs


class ScanMotionTest(unittest.TestCase):
    def test_wrap_and_axis_limits(self):
        q = np.radians([[178, 15, 0, 0, 0, 0], [-178, 12, 3, 0, 0, 0],
                        [-162, -21, 8, 10, 23, 32], [-166, -19, 3, 12, 24, 22]])
        frames = np.vstack([q[0], list(motion_frames(q))])
        v = np.diff(frames, axis=0) / .025
        a = np.diff(v, axis=0) / .025
        self.assertTrue(np.all(abs(v) <= SPEED + 1e-9))
        self.assertTrue(np.all(abs(a) <= ACCEL + 1e-9))
        self.assertTrue(np.all(frames[:,0] > np.pi/2))
        np.testing.assert_allclose(frames[-1], np.unwrap(q,axis=0)[-1])


class ScanTransitionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = Workspace(load_model(ROOT / "arm5.xml"))
        cls.start = next(surface_runs(cls.work, 0, 250, 90, 0, 0, np.zeros(6)))[0]
        cls.goal = next(surface_runs(cls.work, 0, 250, 60, 0, 0, cls.start))[0]

    def test_surface_transition_and_wrist_correction(self):
        work = self.work
        # The original direct interpolation crossed the phantom.
        self.assertTrue(work.clear_at(self.start))
        self.assertTrue(work.clear_at(self.goal))
        self.assertFalse(work.clear_at((self.start + self.goal) / 2))
        frames = scan_transition(work, self.start, self.goal, Event())
        previous = self.start
        budget = SPEED * .025
        for frame in frames:
            self.assertTrue(work.clear_at(frame))
            delta = (frame - previous + np.pi) % (2*np.pi) - np.pi
            step = delta / max(1., np.max(abs(delta) / budget))
            actual = work.flange_locked_step(previous, step, budget)
            self.assertTrue(work.clear_at(actual))
            self.assertTrue(np.all(abs(actual - previous) <= budget + 1e-10))
            previous = actual
        np.testing.assert_allclose(previous, self.goal, atol=1e-6)

    def test_blocked_transition_returns_no_partial_path(self):
        with patch.object(self.work, "clear_at", side_effect=[True, False]):
            with self.assertRaisesRegex(ValueError, "碰撞检查"):
                scan_transition(self.work, self.start, self.goal, Event())

    def test_cancelled_transition(self):
        stop = Event()
        stop.set()
        self.assertEqual(scan_transition(self.work, self.start, self.goal, stop), [])

    def test_force_contact_does_not_exempt_other_links(self):
        work = self.work
        edge = next(surface_runs(work, 0, 250, 142, 0, 0, self.start))[0]
        for nominal, expected in ((self.start, True), (edge, False)):
            self.assertTrue(work.clear_at(nominal))
            control = ProbeControl()
            for _ in range(120):
                pressed = control.correct(work.m, work.d, nominal, 2., .025)
            actual = work.flange_locked_step(nominal, pressed-nominal, SPEED*.025)
            self.assertFalse(work.clear_at(actual))
            # At 142 degrees the J4 case, not just the probe, contacts the phantom.
            self.assertEqual(work.clear_at(actual, probe_indent=control.offset), expected)
