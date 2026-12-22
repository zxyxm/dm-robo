"""Exercise the simulation controller without opening the MuJoCo viewer."""
import time
import unittest
from unittest.mock import patch

import numpy as np

try:
    import tkinter as tk
except ImportError:
    tk = None


@unittest.skipIf(tk is None, "Tk not installed")
class PanelTest(unittest.TestCase):
    def test_rejected_frame_stays_stopped_on_next_manual_tick(self):
        from arm4_panel import Panel

        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        root.withdraw()
        self.addCleanup(root.destroy)
        with (patch.object(Panel, "open_view"), patch.object(root, "after"),
              patch("arm4_panel.comports", return_value=[])):
            panel = Panel(root)
            target = panel.q.copy()
            target[0] += .01
            panel.writing = iter([(target, False)] * 2)
            panel.last_motion = time.monotonic() - .025
            panel.tick()
            accepted = panel.q.copy()
            self.assertTrue(panel.rows[0][0].instate(["disabled"]))
            with patch.object(panel.preview_work, "clear_at", return_value=False):
                panel.tick()
            self.assertIsNone(panel.writing)
            self.assertIn("碰撞检查", panel.status.get())
            np.testing.assert_allclose(panel.q, accepted, atol=1e-12)
            panel.tick()
            np.testing.assert_allclose(panel.q, accepted, atol=1e-12)
