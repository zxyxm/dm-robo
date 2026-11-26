"""Interactive preview of the MIT position trajectory's commanded speed."""
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from .control import MotionProfile


class ProfilePlot(QWidget):
    def __init__(self, speed, acceleration, parent=None):
        super().__init__(parent)
        self.speed = speed
        self.acceleration = acceleration
        self.distance = 0.
        self.drag_scale = None
        self.setMinimumHeight(145)
        self.setToolTip("拖动蓝色拐点：上下调整速度，左右调整加速时间")

    def set_distance(self, distance):
        if self.distance != distance:
            self.distance = distance
        self.update()

    def paintEvent(self, event):
        curve = MotionProfile(abs(self.distance), self.speed.value(), self.acceleration.value())
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), self.palette().base())
        if abs(self.distance) > 5:
            painter.setPen(self.palette().text().color())
            painter.drawText(14, 28, f"目标需要移动 {self.distance:+.2f}°，超过单次 5° 上限。")
            self.handle = None
            return
        left, top = 48, 25
        width, height = max(1, self.width() - 78), self.height() - 54
        bottom = top + height
        time_max, speed_max = self.drag_scale or (
            max(.25, curve.duration * 1.15), max(.2, self.speed.value() * 1.25))
        self.scale = time_max, speed_max

        def point(seconds, velocity):
            return QPointF(left + seconds / time_max * width,
                           bottom - velocity / speed_max * height)

        painter.setPen(self.palette().text().color())
        painter.drawLine(point(0, 0), point(time_max, 0))
        painter.drawLine(point(0, 0), point(0, speed_max))
        painter.drawText(4, 18, "°/s")
        painter.drawText(self.width() - 21, bottom + 16, "s")
        painter.drawText(left, 17, f"行程 {self.distance:+.2f}°    指令峰值 {curve.peak:.2f} °/s"
                         f"    预计 {curve.duration:.2f} s")
        painter.drawText(left, bottom + 17, "0")
        if curve.duration:
            painter.drawText(int(point(curve.duration, 0).x()), bottom + 17, f"{curve.duration:.2f}")
        painter.setClipRect(left - 6, top - 6, width + 12, height + 12)
        self.handle = point(curve.rise, curve.peak)
        painter.setPen(QPen(QColor("#1684dc"), 2))
        painter.drawPolyline(QPolygonF([point(0, 0), self.handle,
                                       point(curve.duration - curve.rise, curve.peak),
                                       point(curve.duration, 0)]))
        if self.distance:
            painter.setBrush(QColor("#1684dc"))
            painter.drawEllipse(self.handle, 5, 5)

    def mousePressEvent(self, event):
        if (event.button() == Qt.MouseButton.LeftButton and self.distance
                and getattr(self, "handle", None) is not None
                and (event.position() - self.handle).manhattanLength() <= 18):
            self.drag_scale = self.scale
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.drag_scale is None:
            return
        time_max, speed_max = self.drag_scale
        point = event.position()
        rise = max(.01, (point.x() - 48) / max(1, self.width() - 78) * time_max)
        speed = (self.height() - 29 - point.y()) / (self.height() - 54) * speed_max
        self.speed.setValue(speed)
        self.acceleration.setValue(self.speed.value() / rise)
        self.update()

    def mouseReleaseEvent(self, event):
        self.drag_scale = None
        self.update()
