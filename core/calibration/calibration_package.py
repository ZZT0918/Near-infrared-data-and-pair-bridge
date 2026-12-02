"""校正包 (Calibration Package)

将【目标域仪器 B】的数据迁移到【源域仪器 A】的可保存/可加载对象。

设计目标：
    - 输入 A(源域) 与 B(目标域) 两台仪器的数据；其波长可相同也可不同。
    - 若波长不同，先把 B 插值到 A 的波长轴（与 FullPipeline 波长对齐口径一致）。
    - 在 A 的波长轴上，用与「模型校正」完全相同的校正方法（CalibrationRegistry）
      训练一个 B→A 的校正器。
    - 保存为一个独立目录（校正包），可在「模型判断」页加载：
      先把待判断数据（B 域）迁移到 A 域，再交给模型判断。

目录结构（package_dir/）：
    calibration_package/
        aligner.joblib        # B原始波长 -> A波长 的插值对齐器
        calibrator.joblib     # A波长轴上的 B->A 校正器（BaseCalibrator）
        index.json            # 元信息（方法名、波长轴、是否配对等）

apply() 流程（对新的 B 域数据）：
    1) 若登记了 B 的原始波长轴且与输入波长一致 → 用 aligner 插值到 A 波长轴
       （aligner.is_needed 会在波长本就一致时自动跳过）。
    2) 用 calibrator 把对齐后的数据映射到 A 的空间。
"""
import json
from pathlib import Path
import numpy as np
import joblib


class CalibrationPackage:
    """B(目标域) -> A(源域) 的可保存校正包"""

    DIR_NAME = "calibration_package"

    def __init__(self,
                 source_wavelengths=None,
                 target_wavelengths=None,
                 aligner=None,
                 calibrator=None,
                 calibration_name="none",
                 paired=False,
                 calibration_params=None,
                 metadata=None):
        self.source_wavelengths = (
            list(source_wavelengths) if source_wavelengths is not None else []
        )
        self.target_wavelengths = (
            list(target_wavelengths) if target_wavelengths is not None else []
        )
        # aligner: 把 B 原始波长插值到 A 波长轴（WavelengthAligner，target=A波长）
        self.aligner = aligner
        # calibrator: 在 A 波长轴上，把 B 映射到 A 空间（BaseCalibrator）
        self.calibrator = calibrator
        self.calibration_name = calibration_name
        self.paired = bool(paired)
        self.calibration_params = calibration_params or {}
        self.metadata = metadata or {}

    # ------------------------------------------------------------------
    def apply(self, X, source_wavelengths=None):
        """把一批 B 域光谱迁移到 A 域空间。

        Args:
            X: (n_samples, n_bands) B 域原始光谱
            source_wavelengths: 这批数据的波长轴（B 的波长）。None 时假定与
                登记的 target_wavelengths 一致。

        Returns:
            (n_samples, n_A_bands) A 域空间的光谱
        """
        X = np.atleast_2d(np.asarray(X, dtype=float))

        # 1) 波长对齐：B 原始波长 -> A 波长轴
        wl = source_wavelengths
        if wl is None:
            wl = self.target_wavelengths if self.target_wavelengths else None

        if self.aligner is not None and wl is not None and len(wl) > 0:
            try:
                if self.aligner.is_needed(wl):
                    X = self.aligner.transform(X, wl)
            except Exception:
                try:
                    X = self.aligner.transform(X, wl)
                except Exception:
                    pass

        # 2) 校正器：A 波长轴上的 B->A 映射
        if self.calibrator is not None:
            X = self.calibrator.transform(X)

        return X

    # ------------------------------------------------------------------
    def save(self, path):
        """保存校正包到 path/calibration_package/"""
        path = Path(path)
        pkg_dir = path / self.DIR_NAME
        pkg_dir.mkdir(parents=True, exist_ok=True)

        joblib.dump(self.aligner, pkg_dir / "aligner.joblib")
        joblib.dump(self.calibrator, pkg_dir / "calibrator.joblib")

        index = {
            "calibration_name": self.calibration_name,
            "paired": self.paired,
            "calibration_params": self.calibration_params,
            "source_wavelengths": self.source_wavelengths,
            "target_wavelengths": self.target_wavelengths,
            "n_source_bands": len(self.source_wavelengths),
            "n_target_bands": len(self.target_wavelengths),
            "metadata": self.metadata,
        }
        with open(pkg_dir / "index.json", "w", encoding="utf-8") as f:
            json.dump(index, f, ensure_ascii=False, indent=2, default=str)

        return str(pkg_dir)

    @classmethod
    def load(cls, path):
        """从目录加载校正包；找不到则返回 None。

        path 可以是校正包目录本身（含 index.json），也可以是它的父目录
        （含 calibration_package/ 子目录）。
        """
        path = Path(path)
        candidates = [path, path / cls.DIR_NAME]
        pkg_dir = None
        for c in candidates:
            if (c / "index.json").exists():
                pkg_dir = c
                break
        if pkg_dir is None:
            return None

        with open(pkg_dir / "index.json", "r", encoding="utf-8") as f:
            index = json.load(f)

        aligner = None
        calibrator = None
        af = pkg_dir / "aligner.joblib"
        cf = pkg_dir / "calibrator.joblib"
        if af.exists():
            aligner = joblib.load(af)
        if cf.exists():
            calibrator = joblib.load(cf)

        return cls(
            source_wavelengths=index.get("source_wavelengths", []),
            target_wavelengths=index.get("target_wavelengths", []),
            aligner=aligner,
            calibrator=calibrator,
            calibration_name=index.get("calibration_name", "none"),
            paired=index.get("paired", False),
            calibration_params=index.get("calibration_params", {}),
            metadata=index.get("metadata", {}),
        )

    @staticmethod
    def is_package(path) -> bool:
        """判断某目录是否是校正包（或含校正包子目录）"""
        if not path:
            return False
        p = Path(path)
        return ((p / "index.json").exists()
                or (p / CalibrationPackage.DIR_NAME / "index.json").exists())
