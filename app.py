#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""应用级初始化与全局上下文"""
import os
import json
import logging
import sys
from pathlib import Path
from datetime import datetime

from core.workspace_store import WorkspaceStore


def _get_bundle_dir() -> Path:
    """Return the directory containing bundled read-only resources."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)).resolve()
    return Path(__file__).parent.resolve()


def _get_runtime_dir() -> Path:
    """Return the persistent directory used for outputs and logs."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent.resolve()
    return Path(__file__).parent.resolve()


class AppContext:
    """全局应用上下文，管理配置、路径、日志"""
    
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if hasattr(self, '_initialized'):
            return
        self._initialized = False
        self.bundle_dir = _get_bundle_dir()
        self.base_dir = _get_runtime_dir()
        self.config_dir = self.bundle_dir / "config"
        self.resources_dir = self.bundle_dir / "resources"
        self.outputs_dir = self.base_dir / "outputs"
        self.default_config = {}
        self.ui_config = {}
        self.method_registry = {}
        self.logger = None
        self.workspace = None
    
    def initialize(self):
        """初始化应用"""
        if self._initialized:
            return
        self._setup_output_dirs()
        self._load_configs()
        self._setup_logging()
        self._initialized = True
    
    def _setup_output_dirs(self):
        """创建输出目录结构"""
        dirs = [
            self.outputs_dir / "extraction",
            self.outputs_dir / "training",
            self.outputs_dir / "calibration",
            self.outputs_dir / "prediction",
            self.outputs_dir / "logs",
            self.outputs_dir / "cache",
            self.outputs_dir / "recent_tasks",
            self.outputs_dir / "workspace",
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)
        self.workspace = WorkspaceStore(self.outputs_dir / "workspace")
    
    def _load_configs(self):
        """加载配置文件"""
        cfg_path = self.config_dir / "default_config.json"
        if cfg_path.exists():
            with open(cfg_path, 'r', encoding='utf-8') as f:
                self.default_config = json.load(f)
        
        ui_path = self.config_dir / "ui_config.json"
        if ui_path.exists():
            with open(ui_path, 'r', encoding='utf-8') as f:
                self.ui_config = json.load(f)
        
        reg_path = self.config_dir / "method_registry.json"
        if reg_path.exists():
            with open(reg_path, 'r', encoding='utf-8') as f:
                self.method_registry = json.load(f)
    
    def _setup_logging(self):
        """初始化日志系统"""
        log_dir = self.outputs_dir / "logs"
        log_file = log_dir / f"app_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
            handlers=[
                logging.FileHandler(str(log_file), encoding='utf-8'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger("HyperSpecApp")
        self.logger.info("应用初始化完成")
    
    def get_output_dir(self, category: str, task_id: str = None) -> Path:
        """获取输出目录"""
        if task_id is None:
            task_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = self.outputs_dir / category / task_id
        out.mkdir(parents=True, exist_ok=True)
        return out
    
    def get_task_subdirs(self, task_dir: Path) -> dict:
        """创建并返回任务子目录"""
        subdirs = {}
        for name in ["tables", "figures", "models", "calibration", "preview", "configs", "logs"]:
            d = task_dir / name
            d.mkdir(parents=True, exist_ok=True)
            subdirs[name] = d
        return subdirs
