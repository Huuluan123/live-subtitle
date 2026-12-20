"""PyQt6 transparent click-through subtitle overlay, API key dialog, and system tray icon."""

from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import Qt, QTimer, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QAction, QColor, QFont, QGuiApplication, QIcon, QPainter, QPixmap
from PyQt6.QtWidgets import (
    QDialog,
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)


def create_tray_icon() -> QIcon:
    """Create a crisp programmatic 'CC' tray icon without requiring external image files."""
    size = 64
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)

    # Dark rounded badge
    painter.setBrush(QColor(22, 27, 38, 245))
    painter.setPen(QColor(56, 189, 248, 255))
    painter.drawRoundedRect(3, 3, size - 6, size - 6, 14, 14)

    # 'CC' text
    font = QFont("Segoe UI", 22, QFont.Weight.Bold)
    painter.setFont(font)
    painter.setPen(QColor(248, 250, 252))
    painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, "CC")
    painter.end()

    return QIcon(pixmap)


class SubtitleOverlay(QWidget):
    """Frameless, always-on-top, transparent, click-through subtitle overlay window."""

    def __init__(self, auto_clear_ms: int = 8000, show_original: bool = True) -> None:
        super().__init__()
        self._enabled = True
        self._show_original = show_original
        self._auto_clear_ms = auto_clear_ms
        self._has_subtitle = False
        self._has_status = False

        self._setup_window_flags()
        self._setup_ui()
        self._position_on_screen()

        self._subtitle_timer = QTimer(self)
        self._subtitle_timer.setSingleShot(True)
        self._subtitle_timer.timeout.connect(self.clear_subtitle)

        self._status_timer = QTimer(self)
        self._status_timer.setSingleShot(True)
        self._status_timer.timeout.connect(self._clear_status)

    def _setup_window_flags(self) -> None:
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

    def _setup_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(16, 8, 16, 16)
        root_layout.setAlignment(Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignHCenter)

        self._container = QFrame(self)
        self._container.setObjectName("subtitleContainer")
        self._container.setStyleSheet(
            """
            QFrame#subtitleContainer {
                background-color: rgba(15, 18, 26, 195);
                border: 1px solid rgba(255, 255, 255, 28);
                border-radius: 14px;
            }
            """
        )

        container_layout = QVBoxLayout(self._container)
        container_layout.setContentsMargins(22, 12, 22, 14)
        container_layout.setSpacing(6)

        # Status / error banner (top of pill)
        self._status_label = QLabel("", self._container)
        self._status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._status_label.setWordWrap(True)
        self._status_label.setFont(QFont("Segoe UI", 10, QFont.Weight.DemiBold))
        self._status_label.setVisible(False)
        container_layout.addWidget(self._status_label)

        # Original speech line (optional, subtle)
        self._original_label = QLabel("", self._container)
        self._original_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._original_label.setWordWrap(True)
        self._original_label.setFont(QFont("Segoe UI", 12))
        self._original_label.setStyleSheet("color: rgba(203, 213, 225, 215); background: transparent;")
        self._original_label.setVisible(False)
        container_layout.addWidget(self._original_label)

        # Translated Vietnamese subtitle (primary)
        self._translated_label = QLabel("", self._container)
        self._translated_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._translated_label.setWordWrap(True)
        self._translated_label.setFont(QFont("Segoe UI", 20, QFont.Weight.Bold))
        self._translated_label.setStyleSheet("color: #FFFFFF; background: transparent;")
        self._translated_label.setVisible(False)

        shadow = QGraphicsDropShadowEffect(self._translated_label)
        shadow.setBlurRadius(10)
        shadow.setColor(QColor(0, 0, 0, 220))
        shadow.setOffset(0, 2)
        self._translated_label.setGraphicsEffect(shadow)

        container_layout.addWidget(self._translated_label)

        root_layout.addWidget(self._container)
        self._container.setVisible(False)

    def _position_on_screen(self) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            self.setGeometry(100, 700, 1000, 220)
            return

        geom = screen.availableGeometry()
        width = min(max(int(geom.width() * 0.72), 680), 1300)
        height = 240
        x = geom.x() + (geom.width() - width) // 2
        y = geom.y() + geom.height() - height - 24
        self.setGeometry(x, y, width, height)
        self._container.setMaximumWidth(width - 32)

    def _refresh_visibility(self) -> None:
        should_show_container = (self._enabled and self._has_subtitle) or self._has_status
        self._container.setVisible(should_show_container)

    @pyqtSlot(str, str)
    def update_subtitle(self, translated_text: str, original_text: str = "") -> None:
        """Update displayed subtitle text (safe to connect from worker pyqtSignals)."""
        if not self._enabled:
            return

        translated = translated_text.strip()
        original = original_text.strip()
        if not translated and not original:
            return

        if original and self._show_original and original != translated:
            self._original_label.setText(original)
            self._original_label.setVisible(True)
        else:
            self._original_label.setText("")
            self._original_label.setVisible(False)

        self._translated_label.setText(translated or original)
        self._translated_label.setVisible(True)
        self._has_subtitle = True
        self._refresh_visibility()

        self._subtitle_timer.start(self._auto_clear_ms)

    @pyqtSlot(str, bool)
    def show_status(self, message: str, is_error: bool = False) -> None:
        """Show a temporary status or error notification in the overlay."""
        text = message.strip()
        if not text:
            return

        color = "#FCA5A5" if is_error else "#7DD3FC"
        self._status_label.setStyleSheet(f"color: {color}; background: transparent;")
        self._status_label.setText(text)
        self._status_label.setVisible(True)
        self._has_status = True
        self._refresh_visibility()

        timeout = 7000 if is_error else 4000
        self._status_timer.start(timeout)

    @pyqtSlot()
    def clear_subtitle(self) -> None:
        self._subtitle_timer.stop()
        self._translated_label.setText("")
        self._translated_label.setVisible(False)
        self._original_label.setText("")
        self._original_label.setVisible(False)
        self._has_subtitle = False
        self._refresh_visibility()

    @pyqtSlot()
    def _clear_status(self) -> None:
        self._status_label.setText("")
        self._status_label.setVisible(False)
        self._has_status = False
        self._refresh_visibility()

    @pyqtSlot(bool)
    def set_subtitles_enabled(self, enabled: bool) -> None:
        self._enabled = enabled
        if not enabled:
            self.clear_subtitle()
        self._refresh_visibility()

    @pyqtSlot(bool)
    def set_show_original(self, show: bool) -> None:
        self._show_original = show
        if not show:
            self._original_label.setVisible(False)
        elif self._original_label.text():
            self._original_label.setVisible(True)


class ApiKeyDialog(QDialog):
    """Dialog to enter, update, or remove the user's Gemini API Key (BYOK)."""

    def __init__(
        self,
        has_existing_key: bool = False,
        notice: Optional[str] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Cài đặt Gemini API Key — AI Live Subtitle")
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowStaysOnTopHint)
        self.setMinimumWidth(460)

        self._deleted = False
        self._api_key: Optional[str] = None

        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        info_text = (
            "Nhập Gemini API Key của bạn (lưu an toàn trong Windows Credential Manager).\n"
            "Lấy API Key miễn phí tại: https://aistudio.google.com/apikey"
        )
        if notice:
            info_text = f"{notice}\n\n{info_text}"

        info_label = QLabel(info_text, self)
        info_label.setWordWrap(True)
        layout.addWidget(info_label)

        status_text = (
            "Trạng thái hiện tại: Đã lưu API Key."
            if has_existing_key
            else "Trạng thái hiện tại: Chưa có API Key."
        )
        status_label = QLabel(status_text, self)
        status_label.setStyleSheet(
            "color: #16A34A; font-weight: 600;"
            if has_existing_key
            else "color: #DC2626; font-weight: 600;"
        )
        layout.addWidget(status_label)

        input_row = QHBoxLayout()
        self._key_input = QLineEdit(self)
        self._key_input.setEchoMode(QLineEdit.EchoMode.Password)
        self._key_input.setPlaceholderText("AIzaSy...")
        input_row.addWidget(self._key_input)

        self._toggle_btn = QPushButton("Hiện", self)
        self._toggle_btn.setCheckable(True)
        self._toggle_btn.setFixedWidth(64)
        self._toggle_btn.toggled.connect(self._on_toggle_visibility)
        input_row.addWidget(self._toggle_btn)
        layout.addLayout(input_row)

        btn_row = QHBoxLayout()
        if has_existing_key:
            delete_btn = QPushButton("Xóa Key đã lưu", self)
            delete_btn.clicked.connect(self._on_delete)
            btn_row.addWidget(delete_btn)

        btn_row.addStretch()

        cancel_btn = QPushButton("Hủy", self)
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        save_btn = QPushButton("Lưu API Key", self)
        save_btn.setDefault(True)
        save_btn.clicked.connect(self._on_save)
        btn_row.addWidget(save_btn)

        layout.addLayout(btn_row)

    @property
    def api_key(self) -> Optional[str]:
        return self._api_key

    @property
    def deleted(self) -> bool:
        return self._deleted

    def _on_toggle_visibility(self, checked: bool) -> None:
        self._key_input.setEchoMode(
            QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password
        )
        self._toggle_btn.setText("Ẩn" if checked else "Hiện")

    def _on_save(self) -> None:
        key = self._key_input.text().strip()
        if not key:
            QMessageBox.warning(self, "Thiếu API Key", "Vui lòng nhập Gemini API Key hợp lệ.")
            return
        self._api_key = key
        self._deleted = False
        self.accept()

    def _on_delete(self) -> None:
        confirm = QMessageBox.question(
            self,
            "Xác nhận xóa",
            "Bạn có chắc muốn xóa Gemini API Key khỏi Windows Credential Manager?",
        )
        if confirm == QMessageBox.StandardButton.Yes:
            self._api_key = None
            self._deleted = True
            self.accept()


class SubtitleTrayIcon(QSystemTrayIcon):
    """System Tray controller for toggling subtitles, managing API Key, and exiting."""

    toggle_subtitles_requested = pyqtSignal(bool)
    toggle_original_requested = pyqtSignal(bool)
    api_key_dialog_requested = pyqtSignal()
    clear_subtitle_requested = pyqtSignal()
    quit_requested = pyqtSignal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(create_tray_icon(), parent)
        self.setToolTip("AI Live Subtitle (Đang hoạt động)")

        self._menu = QMenu()

        self._toggle_action = QAction("Bật phụ đề", self._menu)
        self._toggle_action.setCheckable(True)
        self._toggle_action.setChecked(True)
        self._toggle_action.toggled.connect(self._on_toggle_subtitles)
        self._menu.addAction(self._toggle_action)

        self._original_action = QAction("Hiện văn bản gốc", self._menu)
        self._original_action.setCheckable(True)
        self._original_action.setChecked(True)
        self._original_action.toggled.connect(self.toggle_original_requested.emit)
        self._menu.addAction(self._original_action)

        self._menu.addSeparator()

        api_key_action = QAction("Cài đặt Gemini API Key...", self._menu)
        api_key_action.triggered.connect(self.api_key_dialog_requested.emit)
        self._menu.addAction(api_key_action)

        clear_action = QAction("Xóa phụ đề hiện tại", self._menu)
        clear_action.triggered.connect(self.clear_subtitle_requested.emit)
        self._menu.addAction(clear_action)

        self._menu.addSeparator()

        quit_action = QAction("Thoát", self._menu)
        quit_action.triggered.connect(self.quit_requested.emit)
        self._menu.addAction(quit_action)

        self.setContextMenu(self._menu)
        self.activated.connect(self._on_activated)

    def _on_toggle_subtitles(self, enabled: bool) -> None:
        self.setToolTip(
            "AI Live Subtitle (Đang hoạt động)"
            if enabled
            else "AI Live Subtitle (Đang tạm dừng)"
        )
        self.toggle_subtitles_requested.emit(enabled)

    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.DoubleClick:
            self._toggle_action.setChecked(not self._toggle_action.isChecked())
