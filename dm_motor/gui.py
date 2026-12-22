"""Qt commissioning panel for six Damiao motors."""
from collections import deque
import logging
from logging.handlers import RotatingFileHandler
import math
import os
from pathlib import Path
from queue import Empty, Queue
import sys
from threading import Event
import time

from PySide6.QtCore import QEvent, QThread, Signal
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QHBoxLayout,
    QHeaderView, QLabel, QLineEdit, QMainWindow, QMessageBox, QPushButton,
    QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from .control import (
    CONTROL_MODES, PARAMETERS, CanBus, DisableUnconfirmed, Joint, MotionStopped, U2Can,
    UnsafeMotion, model_candidate, move, set_control_mode, set_motor_ids,
)
from .profile_plot import ProfilePlot


log = logging.getLogger("dm_motor")


def start_logging():
    directory = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "dm_motor"
    directory.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(directory / "run.log", maxBytes=512_000,
                                  backupCount=2, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)


def can_ids(value, *, minimum=1):
    ids = [int(part.strip(), 0) for part in value.split(",")]
    if len(ids) != 6 or len(set(ids)) != 6 or not all(minimum <= n < 0x7ff for n in ids):
        raise ValueError(f"每组需要六个互不重复的标准 CAN ID（0x{minimum:03X}～0x7FE）")
    return ids


class MotorThread(QThread):
    connected = Signal()
    feedback = Signal(int, object)
    motion_done = Signal(str, bool)
    ids_done = Signal(int, object, str)
    zero_done = Signal(int, object, str)
    mode_done = Signal(str, bool)
    parameters = Signal(int, object)
    failed = Signal(str)

    def __init__(self, interface, channel, speed, joints, parent=None):
        super().__init__(parent)
        self.interface, self.channel, self.speed = interface, channel, speed
        self.joints = joints
        self.commands = Queue()
        self.closing = Event()

    def run(self):
        bus = None
        try:
            bus = (U2Can(self.channel, self.speed) if self.interface == "u2can"
                   else CanBus(self.interface, self.channel, self.speed))
            log.info("connected %s %s rate=%s ids=%s", self.interface, self.channel, self.speed,
                     [(motor.slave, motor.master) for motor in self.joints])
            self.connected.emit()
            row = 0
            locked = False
            readings = [{} for _ in self.joints]
            while not self.closing.is_set():
                try:
                    kind, args = self.commands.get(timeout=.06)
                except Empty:
                    motor = self.joints[row]
                    try:
                        if not motor.limits:
                            motor.probe(bus)
                        state = motor.status(bus)
                    except (TimeoutError, ValueError) as exc:
                        motor.limits = ()
                        state = str(exc)
                        if readings[row]:
                            readings[row].clear()
                            self.parameters.emit(row, {})
                    self.feedback.emit(row, state)
                    if motor.limits and len(readings[row]) < len(PARAMETERS):
                        values = readings[row]
                        values.update(zip((21, 22, 23), motor.limits))
                        missing = [rid for rid in PARAMETERS if rid not in values]
                        for rid in missing[:5]:
                            if self.closing.is_set() or not self.commands.empty():
                                break
                            try:
                                values[rid] = motor.parameter(bus, rid)
                            except TimeoutError:
                                values[rid] = None
                        self.parameters.emit(row, values.copy())
                    row = (row + 1) % len(self.joints)
                    continue

                if kind == "parameters":
                    axis, = args
                    readings[axis].clear()
                    self.joints[axis].limits = ()
                    self.parameters.emit(axis, {})
                    continue

                if kind == "mode":
                    axis, mode = args
                    readings[axis].pop(10, None)
                    try:
                        readings[axis][10] = set_control_mode(bus, self.joints[axis], mode)
                    except Exception as exc:
                        locked = True
                        self.mode_done.emit(f"模式切换未确认，运动已锁定。{exc}", True)
                    else:
                        self.mode_done.emit(f"已读回模式 {CONTROL_MODES[mode]}。", False)
                    self.parameters.emit(axis, readings[axis].copy())
                    continue

                if kind == "zero":
                    axis, = args
                    try:
                        state = self.joints[axis].status(bus)
                        if state[0] != 0:
                            raise ValueError("电机须处于失能状态")
                    except Exception as exc:
                        self.zero_done.emit(axis, None, f"置零失败。{exc}")
                    else:
                        self.zero_done.emit(axis, state[1], f"J{axis + 1} 工作零点已设置。")
                        self.feedback.emit(axis, state)
                    continue

                if kind == "ids":
                    axis, slave, master = args
                    try:
                        motor = set_motor_ids(bus, self.joints[axis], slave, master)
                    except Exception as exc:
                        locked = True
                        self.ids_done.emit(axis, None, f"ID 写入结果未确认，运动已锁定。{exc}")
                    else:
                        self.joints[axis] = motor
                        readings[axis].clear()
                        self.parameters.emit(axis, {})
                        self.ids_done.emit(axis, (slave, master), "已发送闪存保存指令，新 ID 已读回确认。")
                    continue

                selected, offsets, stop, options = args
                if locked:
                    self.motion_done.emit("失能待确认，运动已锁定。", True)
                    continue
                started = time.perf_counter()
                trace = deque(maxlen=4096)
                sampled_at = {}
                latest = {}

                def capture(phase, slave, target, state):
                    elapsed = time.perf_counter() - started
                    sample = (elapsed, phase, slave, target, state)
                    if phase == "track":
                        latest[slave] = sample
                        if elapsed - sampled_at.get(slave, -1) < .1:
                            return
                        sampled_at[slave] = elapsed
                    trace.append(sample)

                log.info("motion axes=%s angles_deg=%s absolute=%s speed_deg_s=%.3f accel_deg_s2=%.3f",
                         [i + 1 for i in selected], [round(math.degrees(x), 4) for x in offsets],
                         options.get("absolute", False),
                         math.degrees(options.get("speed", math.radians(3))),
                         math.degrees(options.get("acceleration", math.radians(10))))
                log.info("control mode=%s kp=%s kd=%s", options.get("mode", 1),
                         options.get("kp", 3.), options.get("kd", .15))
                try:
                    rows = {motor.slave: row for row, motor in enumerate(self.joints)}
                    results = move(bus, [self.joints[i] for i in selected], offsets,
                         stop_requested=lambda: stop.is_set() or self.closing.is_set(),
                         on_state=lambda slave, state: self.feedback.emit(rows[slave], state),
                         on_trace=capture, **options)
                    message = "运动结束，已确认失能。"
                    if len(results) == 1 and options.get("mode") != 3:
                        target, actual = next(iter(results.values()))
                        message += (f" 编码器目标 {math.degrees(target):.2f}°，"
                                    f"实际 {math.degrees(actual):.2f}°。")
                except MotionStopped:
                    message = "运动已取消，程序已确认本次使能的电机失能。"
                except DisableUnconfirmed as exc:
                    locked = True
                    message = f"失能未确认，运动已锁定。{exc}"
                except UnsafeMotion as exc:
                    locked = True
                    message = f"运动已中止并锁定，已确认失能。{exc}"
                except Exception as exc:
                    message = f"运动中止。{exc}"
                trace.extend(sorted(sample for slave, sample in latest.items()
                                    if sample[0] != sampled_at[slave]))
                for elapsed, phase, slave, target, state in trace:
                    code, pos, vel, torque, _, _ = state
                    log.info("t=%.3f %s id=0x%03X status=0x%X target_deg=%s actual_deg=%.3f "
                             "actual_deg_s=%.3f torque_Nm=%.3f", elapsed, phase, slave, code,
                             "—" if target is None else f"{math.degrees(target):.3f}",
                             math.degrees(pos), math.degrees(vel), torque)
                log.info("%s", message)
                self.motion_done.emit(message, locked)
        except Exception as exc:
            log.exception("bus failure")
            self.failed.emit(f"通信中断。{exc}")
        finally:
            if bus is not None:
                try:
                    bus.close()
                except Exception as exc:
                    self.failed.emit(f"关闭通信接口失败。{exc}")


class MotorWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("达妙电机调试上位机")
        self.resize(1050, 775)
        self.worker = None
        self.stop_event = None
        self.disable_warning = None
        self.setting_ids = False
        self.switching_mode = False
        self.zeroing = False
        self.origins = [0.] * 6
        self.positions = [None] * 6
        self.motor_parameters = [{} for _ in range(6)]
        self.held_jog = None
        self.online = self.disconnecting = self.close_pending = self.locked = False

        body = QWidget()
        self.setCentralWidget(body)
        layout = QVBoxLayout(body)
        form = QFormLayout()
        self.interface = QComboBox()
        self.interface.addItems(["u2can", "pcan", "socketcan"])
        self.channel = QComboBox()
        self.channel.setEditable(True)
        self.speed = QSpinBox()
        self.speed.setRange(1, 10_000_000)
        self.ids = QLineEdit("1,2,3,4,5,6")
        self.masters = QLineEdit("0x11,0x12,0x13,0x14,0x15,0x16")
        self.settings = [self.interface, self.channel, self.speed, self.ids, self.masters]
        for label, widget in zip(("通信接口", "串口 / CAN 通道", "通信速率",
                                  "命令 CAN ID", "反馈 Master ID"), self.settings):
            form.addRow(label, widget)
        layout.addLayout(form)
        self.interface.currentTextChanged.connect(self.update_channels)
        self.update_channels("u2can")

        buttons = QHBoxLayout()
        self.link = QPushButton("连接")
        self.link.clicked.connect(self.toggle_link)
        self.group = QPushButton("执行六轴相对运动")
        self.group.clicked.connect(lambda: self.start_motion(range(6)))
        self.stop = QPushButton("停止运动")
        self.stop.clicked.connect(self.stop_motion)
        self.id_button = QPushButton("设置 ID")
        self.id_button.clicked.connect(self.edit_motor_ids)
        self.params_button = QPushButton("内部参数")
        self.params_button.clicked.connect(self.open_parameters)
        for widget in (self.link, self.group, self.stop, self.id_button, self.params_button):
            buttons.addWidget(widget)
        layout.addLayout(buttons)

        headers = ["轴", "反馈状态", "位置 °", "速度 rad/s", "力矩 N·m",
                   "MOS °C", "转子 °C", "相对角度 °", "单轴操作"]
        self.table = QTableWidget(6, len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.offsets, self.jog_buttons = [], []
        for row in range(6):
            for col in range(7):
                self.table.setItem(row, col, QTableWidgetItem(f"J{row + 1}" if col == 0 else "—"))
            offset = QDoubleSpinBox()
            offset.setRange(-5, 5)
            offset.setSingleStep(.1)
            button = QPushButton("相对移动")
            button.clicked.connect(lambda checked=False, axis=row: self.start_row_motion(axis))
            self.table.setCellWidget(row, 7, offset)
            self.table.setCellWidget(row, 8, button)
            self.offsets.append(offset)
            self.jog_buttons.append(button)
        layout.addWidget(self.table)
        self.axis_info = QLabel()
        layout.addWidget(self.axis_info)
        modes = QHBoxLayout()
        self.control_mode = QComboBox()
        for value, name in CONTROL_MODES.items():
            self.control_mode.addItem(name, value)
        self.mode_button = QPushButton("切换驱动器模式")
        self.mode_button.clicked.connect(self.change_mode)
        self.kp = self.angle_input(0, 10, 3, "")
        self.kd = self.angle_input(0, 1, .15, "")
        modes.addWidget(QLabel("控制模式"))
        modes.addWidget(self.control_mode)
        modes.addWidget(self.mode_button)
        modes.addWidget(QLabel("MIT Kp"))
        modes.addWidget(self.kp)
        modes.addWidget(QLabel("MIT Kd"))
        modes.addWidget(self.kd)
        modes.addStretch()
        layout.addLayout(modes)
        profile = QHBoxLayout()
        self.axis_speed = self.angle_input(.1, 10, 3, " °/s")
        self.axis_accel = self.angle_input(.1, 60, 10, " °/s²")
        self.step = self.angle_input(.01, 5, .1, " °")
        self.target = self.angle_input(-36000, 36000, 0, " °")
        self.target_mode = QComboBox()
        self.target_mode.addItem("相对定位", "relative")
        self.target_mode.addItem("绝对定位", "absolute")
        for label, widget in (("速度上限", self.axis_speed), ("加速度", self.axis_accel),
                              ("寸动步长", self.step), ("定位目标", self.target)):
            profile.addWidget(QLabel(label))
            profile.addWidget(widget)
        profile.addWidget(self.target_mode)
        layout.addLayout(profile)
        self.curve = ProfilePlot(self.axis_speed, self.axis_accel)
        layout.addWidget(self.curve)
        for widget in (self.axis_speed, self.axis_accel, self.target):
            widget.valueChanged.connect(self.update_profile)
        self.target_mode.currentIndexChanged.connect(self.update_profile)
        actions = QHBoxLayout()
        self.axis_actions = []
        for direction, sign in (("−", -1), ("+", 1)):
            jog = QPushButton(f"按住点动 {direction}")
            jog.pressed.connect(lambda sign=sign, button=jog: self.start_axis("jog", sign, button))
            jog.released.connect(self.release_jog)
            self.axis_actions.append(jog)
        for label, sign in (("寸动 −", -1), ("寸动 +", 1)):
            action = QPushButton(label)
            action.clicked.connect(lambda checked=False, sign=sign: self.start_axis("step", sign))
            self.axis_actions.append(action)
        self.execute_profile = QPushButton("执行曲线")
        self.execute_profile.clicked.connect(lambda: self.start_axis(self.target_mode.currentData(), 1))
        self.zero_button = QPushButton("当前位置置零")
        self.zero_button.clicked.connect(self.set_zero)
        for action in (*self.axis_actions, self.execute_profile, self.zero_button):
            actions.addWidget(action)
        layout.addLayout(actions)
        self.table.currentCellChanged.connect(self.refresh_controls)
        self.control_mode.currentIndexChanged.connect(self.refresh_controls)
        self.notice = QLabel("未连接")
        self.notice.setWordWrap(True)
        layout.addWidget(self.notice)
        self.refresh_controls()

    @staticmethod
    def angle_input(low, high, value, suffix):
        field = QDoubleSpinBox()
        field.setRange(low, high)
        field.setValue(value)
        field.setSuffix(suffix)
        return field

    def update_channels(self, interface):
        self.channel.clear()
        if interface == "u2can":
            from serial.tools.list_ports import comports
            self.channel.addItems([p.device for p in comports()])
            self.speed.setValue(921600)
        else:
            self.channel.addItem("PCAN_USBBUS1" if interface == "pcan" else "can0")
            self.speed.setValue(1000000)

    def refresh_controls(self):
        idle = self.stop_event is None
        ready = (self.online and idle and not self.disconnecting and not self.locked
                 and not self.setting_ids and not self.switching_mode
                 and not self.zeroing and self.held_jog is None)
        self.link.setEnabled(self.worker is None or
                             (self.online and not self.disconnecting and not self.setting_ids
                              and not self.switching_mode))
        row = self.table.currentRow()
        axis_ready = ready and row >= 0 and self.table.item(row, 1).text() == "失能"
        self.id_button.setEnabled(axis_ready)
        self.params_button.setEnabled(row >= 0 and self.online and idle and not self.disconnecting)
        self.zero_button.setEnabled(axis_ready)
        selected = self.control_mode.currentData()
        pos = self.positions[row] if row >= 0 else None
        name = f"J{row + 1}" if row >= 0 else "请选择轴"
        work = "—" if pos is None else f"{math.degrees(pos - self.origins[row]):.2f}°"
        values = self.motor_parameters[row] if row >= 0 else {}
        actual = values.get(10)
        mode_ready = axis_ready and actual == selected
        self.mode_button.setEnabled(axis_ready and actual != selected)
        self.control_mode.setEnabled(idle and not self.switching_mode)
        self.kp.setEnabled(idle and selected == 1)
        self.kd.setEnabled(idle and selected == 1)
        self.target_mode.setEnabled(selected != 3)
        self.target.setEnabled(selected != 3)
        self.step.setEnabled(selected != 3)
        for index, action in enumerate(self.axis_actions):
            action.setEnabled((mode_ready and (selected != 3 or index < 2))
                              or action is self.held_jog)
        limits = [values[rid] for rid in (21, 22, 23) if values.get(rid) is not None]
        model = model_candidate(limits)
        identity = f"型号候选 {model}（量程匹配）" if model else "型号未确认"
        actual_name = CONTROL_MODES.get(actual, f"RID 10 = {actual}" if actual is not None else "待读取")
        self.axis_info.setText(f"单轴调试  {name}    驱动模式 {actual_name}    {identity}    工作位置 {work}")
        self.update_profile()
        self.link.setText("断开" if self.worker else "连接")
        self.stop.setEnabled(not idle and not self.stop_event.is_set())
        for row, (offset, button) in enumerate(zip(self.offsets, self.jog_buttons)):
            offset.setEnabled(idle)
            button.setEnabled(ready and self.table.item(row, 1).text() == "失能"
                              and self.motor_parameters[row].get(10) in (1, 2))
        self.group.setEnabled(ready and all(self.table.item(row, 1).text() == "失能"
                                            and self.motor_parameters[row].get(10) == 1
                                            for row in range(6)))
        for widget in self.settings:
            widget.setEnabled(self.worker is None)

    def toggle_link(self):
        if self.worker:
            self.disconnect()
            return
        try:
            slave = can_ids(self.ids.text())
            master = can_ids(self.masters.text(), minimum=0)
            if set(slave) & set(master):
                raise ValueError("命令 CAN ID 和反馈 Master ID 必须互不重叠")
            channel = self.channel.currentText().strip()
            if not channel:
                raise ValueError("请选择或输入串口 / CAN 通道")
        except ValueError as exc:
            QMessageBox.warning(self, "通信设置", str(exc))
            return
        self.disable_warning = None
        self.worker = MotorThread(self.interface.currentText(), channel, self.speed.value(),
                                  [Joint(s, m) for s, m in zip(slave, master)], self)
        self.worker.connected.connect(self.link_opened)
        self.worker.feedback.connect(self.show_feedback)
        self.worker.motion_done.connect(self.finish_motion)
        self.worker.ids_done.connect(self.finish_ids)
        self.worker.zero_done.connect(self.finish_zero)
        self.worker.mode_done.connect(self.finish_mode)
        self.worker.parameters.connect(self.show_parameters)
        self.worker.failed.connect(self.notice.setText)
        self.worker.finished.connect(self.link_closed)
        self.notice.setText("正在打开通信接口…")
        self.worker.start()
        self.refresh_controls()

    def link_opened(self):
        self.online = True
        if not self.disconnecting:
            self.notice.setText("接口已打开，正在读取电机反馈。")
        self.refresh_controls()

    def disconnect(self):
        self.disconnecting = True
        self.worker.closing.set()
        if self.stop_event is not None:
            self.stop_event.set()
        self.notice.setText(self.disable_warning or "正在断开，等待运动清理…")
        self.refresh_controls()

    def link_closed(self):
        self.worker.deleteLater()
        self.worker = self.stop_event = None
        self.zeroing = False
        self.switching_mode = False
        self.held_jog = None
        self.origins = [0.] * 6
        self.motor_parameters = [{} for _ in range(6)]
        self.setting_ids = False
        self.online = self.disconnecting = self.locked = False
        for row in range(6):
            self.show_feedback(row, None)
        if self.disable_warning:
            self.notice.setText(self.disable_warning)
        elif not self.notice.text().startswith(("通信中断", "关闭通信")):
            self.notice.setText("已断开")
        if self.close_pending:
            if self.disable_warning:
                QMessageBox.warning(self, "失能未确认", self.disable_warning)
            self.close()

    def show_feedback(self, row, state):
        tip = state if isinstance(state, str) else ""
        if state is None or tip:
            self.positions[row] = None
            values = ["离线" if tip else "—"] + ["—"] * 5
        else:
            status, pos, vel, torque, mos, rotor = state
            self.positions[row] = pos
            label = {0: "失能", 1: "使能"}.get(status, f"异常 0x{status:X}")
            values = [label, f"{math.degrees(pos):.2f}", f"{vel:.2f}",
                      f"{torque:.2f}", str(mos), str(rotor)]
        for col, value in enumerate(values, 1):
            self.table.item(row, col).setText(value)
            self.table.item(row, col).setToolTip(tip)
        self.refresh_controls()

    def show_parameters(self, row, values):
        self.motor_parameters[row] = values
        self.refresh_controls()

    def open_parameters(self):
        if not self.params_button.isEnabled():
            return
        row = self.table.currentRow()
        dialog = QDialog(self)
        dialog.setWindowTitle(f"J{row + 1} 内部参数（只读）")
        dialog.resize(560, 600)
        layout = QVBoxLayout(dialog)
        progress = QLabel()
        layout.addWidget(progress)
        table = QTableWidget(len(PARAMETERS), 3)
        table.setHorizontalHeaderLabels(["RID", "参数", "当前值"])
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(table)
        reread = QPushButton("重新读取")
        layout.addWidget(reread)

        def update(axis, values):
            if axis != row:
                return
            progress.setText(f"已查询 {len(values)} / {len(PARAMETERS)} 项")
            for index, (rid, name) in enumerate(PARAMETERS.items()):
                value = values.get(rid)
                if value is None:
                    display = "无回复" if rid in values else "—"
                elif rid in (7, 8):
                    display = f"0x{value:03X}"
                elif rid in (13, 14, 15):
                    display = f"0x{value:08X}"
                    raw = value.to_bytes(4, "little")
                    if all(32 <= byte < 127 for byte in raw):
                        display += f"  ({raw.decode('ascii')}，原始字节)"
                else:
                    display = str(value) if isinstance(value, int) else f"{value:.7g}"
                for col, text in enumerate((str(rid), name, display)):
                    table.setItem(index, col, QTableWidgetItem(text))

        worker = self.worker
        worker.parameters.connect(update)
        worker.finished.connect(dialog.reject)
        reread.clicked.connect(lambda: worker.commands.put(("parameters", (row,))))
        update(row, self.motor_parameters[row])
        dialog.exec()
        if self.worker is worker:
            worker.parameters.disconnect(update)
            worker.finished.disconnect(dialog.reject)
        dialog.deleteLater()

    def start_motion(self, axes):
        axes = list(axes)
        offsets = [math.radians(self.offsets[row].value()) for row in axes]
        self.queue_motion(axes, offsets, **self.profile_options())

    def update_profile(self):
        travel = self.target.value()
        mode = self.control_mode.currentData()
        row = self.table.currentRow()
        if mode == 3:
            self.curve.set_distance(5.)
            self.execute_profile.setEnabled(False)
            return
        if self.target_mode.currentData() == "absolute":
            position = self.positions[row] if row >= 0 else None
            travel = 0. if position is None else travel - math.degrees(position - self.origins[row])
        self.curve.set_distance(travel)
        self.execute_profile.setEnabled(
            self.zero_button.isEnabled() and row >= 0
            and self.motor_parameters[row].get(10) == mode and 0 < abs(travel) <= 5.)

    def profile_options(self, mode=1):
        return {"speed": math.radians(self.axis_speed.value()),
                "acceleration": math.radians(self.axis_accel.value()),
                "mode": mode, "kp": self.kp.value(), "kd": self.kd.value()}

    def start_row_motion(self, row):
        angle = self.offsets[row].value()
        self.table.setCurrentCell(row, 0)
        self.target_mode.setCurrentIndex(0)
        self.target.setValue(angle)
        self.queue_motion([row], [math.radians(angle)],
                          **self.profile_options(self.motor_parameters[row][10]))

    def queue_motion(self, axes, offsets, **options):
        mode = options.get("mode", 1)
        if mode != 1:
            slaves = can_ids(self.ids.text())
            masters = can_ids(self.masters.text(), minimum=0)
            command_id = slaves[axes[0]] + (mode - 1) * 0x100
            if command_id >= 0x7ff or command_id in slaves or command_id in masters:
                self.held_jog = None
                self.notice.setText(f"模式命令 ID 0x{command_id:X} 超出范围或与已配置的 ID 冲突。")
                self.refresh_controls()
                return
        self.stop_event = Event()
        self.worker.commands.put(("move", (axes, offsets, self.stop_event, options)))
        self.notice.setText("正在检查电机并执行相对运动…")
        self.refresh_controls()

    def start_axis(self, mode, sign, jog_button=None):
        if self.stop_event is not None or self.held_jog is not None:
            return
        row = self.table.currentRow()
        angle = {"jog": 5., "step": self.step.value(),
                 "relative": self.target.value(), "absolute": self.target.value()}[mode]
        goal = math.radians(sign * angle)
        if mode == "absolute":
            goal += self.origins[row]
        elif abs(angle) > 5:
            self.notice.setText("相对定位的单次行程限制为 ±5°。")
            return
        self.held_jog = jog_button
        self.queue_motion([row], [goal], absolute=mode == "absolute",
                          **self.profile_options(self.control_mode.currentData()))

    def change_mode(self):
        row = self.table.currentRow()
        self.switching_mode = True
        self.worker.commands.put(("mode", (row, self.control_mode.currentData())))
        self.notice.setText("正在切换并读回驱动器模式…")
        self.refresh_controls()

    def finish_mode(self, message, locked):
        self.switching_mode = False
        self.locked = locked
        self.notice.setText(message)
        self.refresh_controls()

    def release_jog(self):
        if self.held_jog is None:
            return
        self.held_jog = None
        if self.stop_event is not None:
            self.stop_motion()
        else:
            self.refresh_controls()

    def set_zero(self):
        self.zeroing = True
        self.worker.commands.put(("zero", (self.table.currentRow(),)))
        self.refresh_controls()

    def finish_zero(self, row, position, message):
        self.zeroing = False
        if position is not None:
            self.origins[row] = position
        self.notice.setText(message)
        self.refresh_controls()

    def stop_motion(self):
        self.stop_event.set()
        self.notice.setText("正在停止，等待失能确认…")
        self.refresh_controls()

    def finish_motion(self, message, locked):
        self.stop_event = None
        self.locked = locked
        if locked and message.startswith("失能未确认"):
            self.disable_warning = message
        self.notice.setText(message)
        self.refresh_controls()

    def edit_motor_ids(self):
        row = self.table.currentRow()
        slaves = can_ids(self.ids.text())
        masters = can_ids(self.masters.text(), minimum=0)
        dialog = QDialog(self)
        dialog.setWindowTitle(f"J{row + 1} 设置电机 ID")
        form = QFormLayout(dialog)
        slave = QLineEdit(f"0x{slaves[row]:03X}")
        master = QLineEdit(f"0x{masters[row]:03X}")
        form.addRow("命令 CAN ID", slave)
        form.addRow("反馈 Master ID", master)
        form.addRow(QLabel("仅连接目标电机。确认后将写入驱动器并保存到闪存。"))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save |
                                   QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if not dialog.exec() or not self.id_button.isEnabled():
            return
        try:
            new_ids = int(slave.text(), 0), int(master.text(), 0)
            if new_ids == (slaves[row], masters[row]):
                return
            slaves[row], masters[row] = new_ids
            can_ids(",".join(map(str, slaves)))
            can_ids(",".join(map(str, masters)), minimum=0)
            if set(slaves) & set(masters):
                raise ValueError("命令 CAN ID 和反馈 Master ID 必须互不重叠")
        except ValueError as exc:
            QMessageBox.warning(self, "ID 设置", str(exc))
            return
        self.setting_ids = True
        self.worker.commands.put(("ids", (row, *new_ids)))
        self.notice.setText("正在写入并验证电机 ID…")
        self.refresh_controls()

    def finish_ids(self, row, ids, message):
        self.setting_ids = False
        if ids is None:
            self.locked = True
        else:
            self.origins[row] = 0.
            for field, new_id in zip((self.ids, self.masters), ids):
                values = field.text().split(",")
                values[row] = f"0x{new_id:03X}"
                field.setText(",".join(values))
            self.show_feedback(row, None)
        self.notice.setText(message)
        self.refresh_controls()

    def changeEvent(self, event):
        if event.type() == QEvent.Type.ActivationChange and not self.isActiveWindow():
            self.release_jog()
        super().changeEvent(event)

    def closeEvent(self, event):
        if self.worker is None:
            event.accept()
        else:
            self.close_pending = True
            self.disconnect()
            event.ignore()


def main():
    start_logging()
    app = QApplication(sys.argv)
    window = MotorWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
