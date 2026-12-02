"""基础Worker"""
from PySide6.QtCore import QThread, Signal


class BaseWorker(QThread):
    """通用后台工作线程"""
    progress = Signal(int, str)  # 百分比, 消息
    log = Signal(str, str)      # 消息, 级别(INFO/WARNING/ERROR/SUCCESS)
    result = Signal(object)     # 结果对象
    error = Signal(str)         # 错误消息
    finished_signal = Signal()  # 完成信号
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._cancelled = False
    
    def cancel(self):
        """请求取消"""
        self._cancelled = True
    
    def is_cancelled(self) -> bool:
        """检查是否已取消"""
        return self._cancelled
    
    def emit_log(self, message: str, level: str = "INFO"):
        """发送日志"""
        self.log.emit(message, level)
    
    def emit_progress(self, percent: int, message: str = ""):
        """发送进度"""
        self.progress.emit(percent, message)
    
    def run(self):
        """子类重写"""
        try:
            self._cancelled = False
            self.do_work()
        except Exception as e:
            self.error.emit(str(e))
        finally:
            self.finished_signal.emit()
    
    def do_work(self):
        """子类实现具体工作"""
        raise NotImplementedError
