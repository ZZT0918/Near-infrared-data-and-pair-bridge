"""日志系统"""
import logging
from PySide6.QtCore import QObject, Signal


class GUILogHandler(logging.Handler, QObject):
    """将日志桥接到GUI"""
    log_signal = Signal(str, str)
    
    def __init__(self):
        logging.Handler.__init__(self)
        QObject.__init__(self)
    
    def emit(self, record):
        msg = self.format(record)
        level = record.levelname
        self.log_signal.emit(msg, level)


def setup_gui_logger(name: str = "HyperSpecApp") -> tuple:
    """设置GUI日志"""
    logger = logging.getLogger(name)
    handler = GUILogHandler()
    handler.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s',
                                          datefmt='%H:%M:%S'))
    logger.addHandler(handler)
    return logger, handler
