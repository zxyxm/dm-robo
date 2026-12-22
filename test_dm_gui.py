"""Offscreen Qt checks, optional for installations with only simulation dependencies."""
import os
import unittest
from unittest.mock import patch

try:
    from PySide6.QtWidgets import QApplication
except ModuleNotFoundError:
    QApplication = None
else:
    from dm_motor.gui import MotorThread, MotorWindow


@unittest.skipIf(QApplication is None, "PySide6 not installed")
class MotorWindowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(os.environ, QT_QPA_PLATFORM="offscreen"):
            cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        with patch("serial.tools.list_ports.comports", return_value=[]):
            self.window = window = MotorWindow()
        window.worker = MotorThread("mock", "mock", 1, [], window)
        window.online = True
        window.table.setCurrentCell(0, 0)
        window.show_feedback(0, (0, 0., 0., 0., 22, 22))
        window.show_parameters(0, {10: 1})
        window.offsets[0].setValue(2)

    def tearDown(self):
        self.window.deleteLater()

    def test_modal_parameters_unavailable_until_motion_cleanup(self):
        window = self.window
        self.assertTrue(window.params_button.isEnabled())
        window.start_row_motion(0)
        self.assertTrue(window.stop.isEnabled())
        self.assertFalse(window.params_button.isEnabled())
        with patch("dm_motor.gui.QDialog") as dialog:
            window.open_parameters()
            dialog.assert_not_called()
        window.stop.click()
        self.assertTrue(window.stop_event.is_set())
        self.assertFalse(window.params_button.isEnabled())
        window.finish_motion("已停止", False)
        self.assertTrue(window.params_button.isEnabled())

    def test_disable_warning_survives_disconnect(self):
        window = self.window
        window.start_row_motion(0)
        window.finish_motion("失能未确认，运动已锁定。", True)
        window.disconnect()
        window.link_closed()
        self.assertIn("失能未确认", window.notice.text())
