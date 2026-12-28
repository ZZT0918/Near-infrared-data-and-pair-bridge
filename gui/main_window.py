"""主窗口与跨页面工作流。"""
import os
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QScrollArea,
    QStackedWidget,
    QStatusBar,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from core.project_file import load_project, save_project
from core.constants import APP_NAME
from core.task_queue import TaskQueueStore
from gui.dialogs.about_dialog import AboutDialog
from gui.dialogs.help_dialog import HelpDialog
from gui.dialogs.model_manager_dialog import ModelManagerDialog
from gui.dialogs.task_queue_dialog import TaskQueueDialog
from gui.dialogs.workflow_wizard_dialog import WorkflowWizardDialog
from gui.i18n import (
    APP_NAME_EN,
    LANGUAGE_EN,
    get_language_manager,
    retranslate_widget,
    tr,
)
from gui.pages.calibration_package_page import CalibrationPackagePage
from gui.pages.calibration_page import CalibrationPage
from gui.pages.extraction_page import ExtractionPage
from gui.pages.prediction_page import PredictionPage
from gui.pages.training_page import TrainingPage
from gui.project_state import collect_page_state, restore_page_state
from gui.widgets.file_selector import FileSelector


class MainWindow(QMainWindow):
    """主窗口。"""

    PAGE_NAMES = [
        "数据提取",
        "模型训练",
        "数据校正",
        "训练校正包",
        "模型判断",
    ]

    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self._language_manager = get_language_manager()
        self.current_project_path = ""
        self._task_store = TaskQueueStore(
            self.ctx.outputs_dir / "workspace"
        )
        self._task_dialog = None
        self._workflow_dialog = None
        self._active_queue_task = None
        self._queue_auto_run = False

        self.setWindowTitle(APP_NAME)
        self._fit_to_screen()

        self._setup_toolbar()
        self._setup_central()
        self._setup_statusbar()
        self._connect_signals()
        self._update_language_button()
        retranslate_widget(self)

    def _setup_toolbar(self):
        """设置主工具栏。"""
        toolbar = QToolBar("主工具栏")
        toolbar.setIconSize(QSize(20, 20))
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        toolbar.addAction("新建任务", self._new_task)
        toolbar.addAction("打开项目", self._open_project)
        toolbar.addAction("保存项目", self._save_project)
        self.recent_button = QToolButton()
        self.recent_button.setText("最近项目")
        self.recent_button.setPopupMode(QToolButton.InstantPopup)
        self.recent_menu = QMenu(self.recent_button)
        self.recent_button.setMenu(self.recent_menu)
        toolbar.addWidget(self.recent_button)
        toolbar.addSeparator()
        toolbar.addAction("流程向导", self._show_workflow_wizard)
        toolbar.addAction("任务队列", self._show_task_queue)
        toolbar.addAction("模型包管理", self._show_model_manager)
        toolbar.addSeparator()
        toolbar.addAction("打开输出目录", self._open_output)
        toolbar.addAction("打开日志目录", self._open_logs)
        toolbar.addAction("适应屏幕", self._fit_to_screen)
        toolbar.addSeparator()
        toolbar.addAction("帮助", self._show_help)
        toolbar.addAction("关于", self._show_about)
        toolbar.addSeparator()
        self.language_button = QToolButton()
        self.language_button.setObjectName("languageButton")
        self.language_button.setProperty("_i18n_skip", True)
        self.language_button.setMinimumWidth(52)
        self.language_button.clicked.connect(self._toggle_language)
        toolbar.addWidget(self.language_button)
        self._refresh_recent_projects()

    def _setup_central(self):
        """设置中央页面。"""
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(4, 4, 4, 4)
        main_layout.setSpacing(4)

        self.nav_list = QListWidget()
        self.nav_list.setFixedWidth(120)
        self.nav_list.setFont(QFont("Microsoft YaHei", 10))
        for name in self.PAGE_NAMES:
            item = QListWidgetItem(name)
            item.setTextAlignment(Qt.AlignCenter)
            item.setSizeHint(QSize(110, 50))
            self.nav_list.addItem(item)

        page_background = QColor("#f5f5f5")
        page_palette = self.palette()
        page_palette.setColor(QPalette.Window, page_background)
        page_palette.setColor(QPalette.Base, page_background)
        page_palette.setColor(QPalette.Button, page_background)

        self.stack = QStackedWidget()
        self.stack.setObjectName("pageStack")
        self.stack.setPalette(page_palette)
        self.stack.setAutoFillBackground(True)
        self.extraction_page = ExtractionPage(self.ctx)
        self.training_page = TrainingPage(self.ctx)
        self.calibration_page = CalibrationPage(self.ctx)
        self.calibration_package_page = CalibrationPackagePage(self.ctx)
        self.prediction_page = PredictionPage(self.ctx)
        self.pages = [
            self.extraction_page,
            self.training_page,
            self.calibration_page,
            self.calibration_package_page,
            self.prediction_page,
        ]
        for page in self.pages:
            page.setPalette(page_palette)
            page.setAutoFillBackground(True)
            self.stack.addWidget(page)

        from PySide6.QtWidgets import QHBoxLayout

        layout = QHBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self.nav_list)

        self.page_scroll = QScrollArea()
        self.page_scroll.setObjectName("pageScrollArea")
        self.page_scroll.setWidgetResizable(True)
        self.page_scroll.setFrameShape(QFrame.NoFrame)
        self.page_scroll.setPalette(page_palette)
        self.page_scroll.setBackgroundRole(QPalette.Window)
        self.page_scroll.setAutoFillBackground(True)
        self.page_scroll.setWidget(self.stack)
        viewport = self.page_scroll.viewport()
        viewport.setPalette(page_palette)
        viewport.setBackgroundRole(QPalette.Window)
        viewport.setAutoFillBackground(True)
        layout.addWidget(self.page_scroll, 1)
        main_layout.addLayout(layout)

        self.nav_list.setCurrentRow(0)

    def _fit_to_screen(self):
        """按当前屏幕可用区域调整窗口，适配笔记本和小屏缩放。"""
        screen = self.screen() or QApplication.primaryScreen()
        if screen is None:
            self.resize(1200, 760)
            return

        available = screen.availableGeometry()
        preferred_width, preferred_height = 1400, 900
        margin = 24
        width = min(
            preferred_width,
            max(760, available.width() - margin * 2),
        )
        height = min(
            preferred_height,
            max(560, available.height() - margin * 2),
        )
        width = min(width, available.width())
        height = min(height, available.height())

        self.setMinimumSize(
            min(920, width),
            min(600, height),
        )
        self.resize(width, height)
        self.move(
            available.x() + max(0, (available.width() - width) // 2),
            available.y() + max(0, (available.height() - height) // 2),
        )

    def _setup_statusbar(self):
        """设置状态栏。"""
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_label = QLabel("就绪")
        self.status_bar.addWidget(self.status_label, 1)
        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedWidth(200)
        self.progress_bar.setFixedHeight(16)
        self.progress_bar.setVisible(False)
        self.status_bar.addPermanentWidget(self.progress_bar)

    def _toggle_language(self):
        """Switch the whole interface between Chinese and English."""
        self._language_manager.toggle()
        self._update_language_button()
        retranslate_widget(self)

    def _update_language_button(self):
        if self._language_manager.language == LANGUAGE_EN:
            self.language_button.setText("中文")
            self.language_button.setToolTip("Switch to Chinese")
        else:
            self.language_button.setText("EN")
            self.language_button.setToolTip("Switch to English")

    def _connect_signals(self):
        """连接导航、页面联动和任务完成状态。"""
        self.nav_list.currentRowChanged.connect(
            self.stack.setCurrentIndex
        )
        self.extraction_page.send_to_training.connect(
            self._send_to_training
        )
        self.training_page.send_to_calibration.connect(
            self._send_to_calibration
        )
        self.calibration_page.send_to_prediction.connect(
            self._send_to_prediction
        )
        self.calibration_package_page.send_to_prediction.connect(
            self._send_package_to_prediction
        )
        for controller in (
            self.extraction_page.controller,
            self.training_page.controller,
            self.calibration_page.controller,
            self.calibration_package_page.controller,
            self.prediction_page.controller,
        ):
            controller.task_finished.connect(self._on_task_finished)

    def _refresh_recent_projects(self):
        """刷新最近项目菜单。"""
        self.recent_menu.clear()
        records = self.ctx.workspace.recent_projects()
        if not records:
            empty = self.recent_menu.addAction("暂无最近项目")
            empty.setEnabled(False)
            retranslate_widget(self.recent_menu)
            return
        for record in records:
            path = record.get("path", "")
            action = self.recent_menu.addAction(
                record.get("name") or Path(path).stem
            )
            action.setToolTip(path)
            action.triggered.connect(
                lambda _checked=False, project=path:
                self._open_project_path(project)
            )
        retranslate_widget(self.recent_menu)

    def _collect_project_state(self):
        return {
            "current_page": self.stack.currentIndex(),
            "pages": {
                name: collect_page_state(page)
                for name, page in zip(self.PAGE_NAMES, self.pages)
            },
        }

    def _apply_project_state(self, state):
        pages = state.get("pages", {})
        for name, page in zip(self.PAGE_NAMES, self.pages):
            restore_page_state(page, pages.get(name, {}))

        # 表头下拉框需要实际读取文件后再恢复一次。
        training_state = pages.get("模型训练", {})
        training_path = training_state.get("selectors", {}).get(
            "data_selector", ""
        )
        if training_path:
            self.training_page.controller._load_header()
            restore_page_state(self.training_page, training_state)

        calibration_state = pages.get("数据校正", {})
        source_path = calibration_state.get("selectors", {}).get(
            "source_selector", ""
        )
        if source_path:
            self.calibration_page.controller._load_columns()
            restore_page_state(self.calibration_page, calibration_state)

        page_index = int(state.get("current_page", 0))
        if 0 <= page_index < self.stack.count():
            self.nav_list.setCurrentRow(page_index)

    def _new_task(self):
        answer = QMessageBox.question(
            self,
            "新建任务",
            "清空当前页面的文件与输出路径并开始新任务？"
            "参数设置会保留。",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        for page in self.pages:
            for widget in vars(page).values():
                if isinstance(widget, FileSelector):
                    widget.set_path("")
            log_edit = getattr(page, "log_edit", None)
            if log_edit is not None:
                log_edit.clear()
        self.current_project_path = ""
        self.nav_list.setCurrentRow(0)
        self.setWindowTitle(APP_NAME)
        self._set_status("已新建空白任务")

    def _open_project(self):
        path, _selected_filter = QFileDialog.getOpenFileName(
            self,
            tr("打开 HyperSpec NIR 项目"),
            str(self.ctx.outputs_dir),
            tr("HyperSpec NIR 项目 (*.hsproj);;所有文件 (*)"),
        )
        if path:
            self._open_project_path(path)

    def _open_project_path(self, path):
        try:
            state = load_project(path)
            self._apply_project_state(state)
            self.current_project_path = str(Path(path).resolve())
            self.ctx.workspace.add_recent_project(
                self.current_project_path
            )
            self._refresh_recent_projects()
            self.setWindowTitle(
                f"{Path(path).stem} - {APP_NAME_EN}"
            )
            self._set_status(f"已打开项目: {path}")
        except Exception as exc:
            QMessageBox.warning(self, "打开项目失败", str(exc))

    def _save_project(self):
        if not self.current_project_path:
            path, _selected_filter = QFileDialog.getSaveFileName(
                self,
                tr("保存 HyperSpec NIR 项目"),
                str(
                    self.ctx.outputs_dir
                    / f"项目_{datetime.now():%Y%m%d_%H%M%S}.hsproj"
                ),
                tr("HyperSpec NIR 项目 (*.hsproj)"),
            )
            if not path:
                return
        else:
            path = self.current_project_path
        try:
            saved_path = save_project(
                path, self._collect_project_state()
            )
            self.current_project_path = str(saved_path.resolve())
            self.ctx.workspace.add_recent_project(
                self.current_project_path
            )
            self._refresh_recent_projects()
            self.setWindowTitle(
                f"{saved_path.stem} - {APP_NAME_EN}"
            )
            self._set_status(f"项目已保存: {saved_path}")
        except Exception as exc:
            QMessageBox.warning(self, "保存项目失败", str(exc))

    def _workflow_statuses(self):
        return [
            self.extraction_page.send_btn.isEnabled(),
            self.training_page.send_btn.isEnabled(),
            self.calibration_page.send_btn.isEnabled(),
            self.calibration_package_page.send_btn.isEnabled(),
            self.prediction_page.controller._latest_result is not None,
        ]

    def _show_workflow_wizard(self):
        if self._workflow_dialog is not None:
            self._workflow_dialog.close()
        dialog = WorkflowWizardDialog(
            self._workflow_statuses(), self
        )
        dialog.page_requested.connect(self.nav_list.setCurrentRow)
        dialog.finished.connect(
            lambda _result: setattr(self, "_workflow_dialog", None)
        )
        self._workflow_dialog = dialog
        dialog.show()

    def _show_model_manager(self):
        dialog = ModelManagerDialog(self.ctx.outputs_dir, self)
        dialog.model_selected.connect(self._set_prediction_model)
        dialog.exec()

    def _set_prediction_model(self, model_path):
        self.prediction_page.set_model_and_calibration(model_path, "")
        self.prediction_page.controller._load_model_info()
        self.nav_list.setCurrentRow(4)

    def _current_task_definition(self):
        index = self.stack.currentIndex()
        stage = self.PAGE_NAMES[index]
        config = {}
        output_dir = ""

        if index == 0:
            controller = self.extraction_page.controller
            input_dir = self.extraction_page.input_selector.get_path()
            if not input_dir:
                return None, "请先选择提取输入目录"
            output_dir = self.extraction_page.output_selector.get_path()
            config = {
                "input_dir": input_dir,
                "output_dir": output_dir,
                "recursive": (
                    self.extraction_page.recursive_check.isChecked()
                ),
                "params": asdict(controller._get_params()),
            }
        elif index == 1:
            controller = self.training_page.controller
            data_file = self.training_page.data_selector.get_path()
            if not data_file:
                return None, "请先选择训练数据文件"
            config = controller._get_config()
            config["data_file"] = data_file
            output_dir = self.training_page.output_selector.get_path()
            config["output_dir"] = output_dir
        elif index == 2:
            controller = self.calibration_page.controller
            source_file = (
                self.calibration_page.source_selector.get_path()
            )
            target_files = [
                self.calibration_page.target1_selector.get_path(),
                self.calibration_page.target2_selector.get_path(),
            ]
            target_files = [path for path in target_files if path]
            if not source_file or not target_files:
                return None, "请先选择源域和至少一个目标域文件"
            config = controller._get_config()
            config.update({
                "source_file": source_file,
                "target_files": target_files,
            })
            output_dir = (
                self.calibration_page.output_selector.get_path()
            )
            config["output_dir"] = output_dir
        elif index == 3:
            controller = self.calibration_package_page.controller
            source_file = (
                self.calibration_package_page.source_selector.get_path()
            )
            target_file = (
                self.calibration_package_page.target_selector.get_path()
            )
            if not source_file or not target_file:
                return None, "请先选择仪器A和仪器B数据"
            config = controller._get_config()
            config.update({
                "source_file": source_file,
                "target_file": target_file,
            })
            output_dir = (
                self.calibration_package_page.output_selector.get_path()
            )
            config["output_dir"] = output_dir
        else:
            controller = self.prediction_page.controller
            output_dir = (
                self.prediction_page.output_selector.get_path()
            )
            if self.prediction_page.entry_tabs.currentIndex() == 2:
                input_dir = (
                    self.prediction_page.data_selector.get_path()
                )
                if not input_dir:
                    return None, "请先选择快速判断输入文件夹"
                config = {
                    "mode": "快速判断",
                    "quick_input_dir": input_dir,
                    "quick_recursive": (
                        self.prediction_page.quick_recursive_check
                        .isChecked()
                    ),
                    "model_dir": (
                        self.prediction_page.model_selector.get_path()
                    ),
                    "calibration_dir": (
                        self.prediction_page.cal_selector.get_path()
                    ),
                    "align_wavelength": (
                        self.prediction_page.align_check.isChecked()
                    ),
                    "output_probability": (
                        self.prediction_page.prob_check.isChecked()
                    ),
                    "review_mode": False,
                }
            else:
                config = controller._get_config()
            config["output_dir"] = output_dir
        return (stage, config, output_dir), ""

    def _show_task_queue(self):
        if self._task_dialog is not None:
            self._task_dialog.raise_()
            self._task_dialog.activateWindow()
            return
        dialog = TaskQueueDialog(self._task_store, self)
        dialog.add_current_requested.connect(
            self._add_current_to_queue
        )
        dialog.run_next_requested.connect(self._run_next_queue_task)
        dialog.cancel_requested.connect(self._cancel_queue_task)
        dialog.finished.connect(self._on_task_dialog_closed)
        self._task_dialog = dialog
        dialog.show()

    def _on_task_dialog_closed(self, _result):
        self._queue_auto_run = False
        self._task_dialog = None

    def _add_current_to_queue(self):
        definition, error = self._current_task_definition()
        if definition is None:
            QMessageBox.information(self, "任务队列", error)
            return
        stage, config, output_dir = definition
        source_name = (
            config.get("quick_input_dir")
            or config.get("data_file")
            or config.get("source_file")
            or config.get("input_dir")
            or ""
        )
        label = Path(source_name).name if source_name else stage
        task = self._task_store.add_task(
            f"{stage}: {label}", stage, config, output_dir
        )
        if self._task_dialog is not None:
            self._task_dialog.refresh()
        self._set_status(f"任务已加入队列: {task['name']}")

    def _run_next_queue_task(self):
        if self._active_queue_task is not None:
            return
        self._queue_auto_run = True
        task = self._task_store.next_pending()
        if task is None:
            self._queue_auto_run = False
            self._set_status("任务队列中没有待执行任务")
            if self._task_dialog is not None:
                self._task_dialog.refresh()
            return
        self._start_queue_task(task)

    def _start_queue_task(self, task):
        stage = task.get("stage", "")
        stage_index = {
            "数据提取": 0,
            "模型训练": 1,
            "数据校正": 2,
            "训练校正包": 3,
            "模型判断": 4,
        }.get(stage)
        if stage_index is None:
            self._task_store.mark_failed(
                task["id"], f"不支持的任务阶段: {stage}"
            )
            return
        self.nav_list.setCurrentRow(stage_index)
        controller = self.pages[stage_index].controller
        self._task_store.mark_running(task["id"])
        self._active_queue_task = task["id"]
        self._set_status(f"正在执行队列任务: {task['name']}")
        if self._task_dialog is not None:
            self._task_dialog.refresh()
        try:
            started = controller.run_task(task.get("config") or {})
        except Exception as exc:
            started = False
            error = str(exc)
        else:
            error = controller.last_message or "任务未能启动"
        if not started:
            self._task_store.mark_failed(task["id"], error)
            self._active_queue_task = None
            if self._task_dialog is not None:
                self._task_dialog.refresh()
            if self._queue_auto_run:
                QTimer.singleShot(0, self._run_next_queue_task)

    def _on_task_finished(self, success, message):
        if self._active_queue_task is None:
            return
        task_id = self._active_queue_task
        self._active_queue_task = None
        if success:
            self._task_store.mark_completed(task_id, message)
        else:
            self._task_store.mark_failed(task_id, message)
        if self._task_dialog is not None:
            self._task_dialog.refresh()
        self._set_status(
            "队列任务完成" if success else f"队列任务失败: {message}"
        )
        if self._queue_auto_run:
            QTimer.singleShot(300, self._run_next_queue_task)

    def _cancel_queue_task(self):
        if self._active_queue_task is None:
            return
        task_id = self._active_queue_task
        stage = self._task_store.get(task_id).get("stage", "")
        index = self.PAGE_NAMES.index(stage) if stage in self.PAGE_NAMES else -1
        if index >= 0:
            self.pages[index].controller._stop()
        self._task_store.mark_cancelled(task_id)
        self._active_queue_task = None
        self._queue_auto_run = False
        if self._task_dialog is not None:
            self._task_dialog.refresh()

    def _send_package_to_prediction(self, package_dir):
        self.prediction_page.cal_selector.set_path(package_dir)
        self.prediction_page.log_edit.append_log(
            f"已接收校正包: {package_dir}", "INFO"
        )
        self.nav_list.setCurrentRow(4)

    def _send_to_training(self, file_path):
        self.training_page.set_data_file(file_path)
        self.nav_list.setCurrentRow(1)

    def _send_to_calibration(self, config):
        self.calibration_page.set_from_training(config)
        self.nav_list.setCurrentRow(2)

    def _send_to_prediction(self, model_path, cal_path):
        self.prediction_page.set_model_and_calibration(
            model_path, cal_path
        )
        self.nav_list.setCurrentRow(4)

    def set_progress(self, value, message=""):
        if value >= 0:
            self.progress_bar.setVisible(True)
            self.progress_bar.setValue(value)
        else:
            self.progress_bar.setVisible(False)
        if message:
            self._set_status(message)

    def _set_status(self, message):
        self.status_label.setText(message)
        retranslate_widget(self.status_label)

    def _open_output(self):
        path = str(self.ctx.outputs_dir)
        if os.name == "nt":
            os.startfile(path)
        else:
            os.system(f'xdg-open "{path}"')

    def _open_logs(self):
        path = str(self.ctx.outputs_dir / "logs")
        if os.name == "nt":
            os.startfile(path)
        else:
            os.system(f'xdg-open "{path}"')

    def _show_help(self):
        HelpDialog(self).exec()

    def _show_about(self):
        AboutDialog(self).exec()
