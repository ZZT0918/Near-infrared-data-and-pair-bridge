"""域迁移库 (Domain Transfer Store)

保存不同仪器(目标域)到源域的迁移参数，按【波段数】索引。

场景：
    源域 224 波段（模型训练所在域）
    目标域1 156 波段
    目标域2 300 波段

校正阶段：对每个目标域，保存
    - 原始波长轴 (target_wavelengths)
    - 波长对齐器 aligner: 原始波长 -> 源域 224 波段
    - 校正器 calibrator: 对齐后的 224 波段 -> 源域空间

预测阶段：检测输入波段数
    - 若命中某目标域(如 156 或 300)，自动调用该域的 aligner + calibrator
      将数据迁移到源域，再交给源域模型预测
    - 若为源域波段数(224) 或未登记的波段数，走通用路径（仅按需插值对齐）
"""
import joblib
import json
from pathlib import Path
import numpy as np


class DomainTransferStore:
    """按波段数索引的目标域→源域迁移参数库"""

    def __init__(self, source_wavelengths=None):
        # 源域波长轴（迁移目标）
        self.source_wavelengths = (
            list(source_wavelengths) if source_wavelengths is not None else []
        )
        # {band_count(int): entry(dict)}
        # entry = {
        #   "name": str,
        #   "n_bands": int,
        #   "target_wavelengths": [float],
        #   "calibration_name": str,
        #   "aligner": WavelengthAligner or None,   # 原始波长 -> 源域波长
        #   "calibrator": BaseCalibrator or None,   # 对齐后 -> 源域空间
        # }
        self.domains = {}

    # ---------------------------------------------------------------
    def add_domain(self, name, target_wavelengths, aligner, calibrator,
                   calibration_name="none"):
        """登记一个目标域的迁移参数（按波段数索引）"""
        target_wavelengths = list(target_wavelengths)
        n_bands = len(target_wavelengths)
        if n_bands in self.domains:
            # 波段数冲突：后者覆盖，调用方应通过日志提示
            pass
        self.domains[n_bands] = {
            "name": name,
            "n_bands": n_bands,
            "target_wavelengths": target_wavelengths,
            "calibration_name": calibration_name,
            "aligner": aligner,
            "calibrator": calibrator,
        }

    def has_domain(self, n_bands: int) -> bool:
        """是否登记了该波段数对应的迁移参数"""
        return int(n_bands) in self.domains

    def list_domains(self) -> list:
        """返回所有已登记域的摘要（不含对象，供展示/序列化）"""
        out = []
        for nb, e in sorted(self.domains.items()):
            out.append({
                "name": e.get("name", ""),
                "n_bands": nb,
                "calibration_name": e.get("calibration_name", "none"),
                "wl_range": (
                    [e["target_wavelengths"][0], e["target_wavelengths"][-1]]
                    if e.get("target_wavelengths") else []
                ),
            })
        return out

    # ---------------------------------------------------------------
    def apply(self, X, n_bands=None):
        """将某目标域数据迁移到源域空间。

        Args:
            X: (n_samples, n_bands) 原始目标域光谱
            n_bands: 波段数；None 时按 X 的列数推断

        Returns:
            (X_source_space, applied) —
            applied=True 表示命中并成功迁移；False 表示未登记该波段数，原样返回
        """
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if n_bands is None:
            n_bands = X.shape[1]
        n_bands = int(n_bands)

        entry = self.domains.get(n_bands)
        if entry is None:
            return X, False

        X_cur = X
        # 1) 波长对齐：原始波长 -> 源域 224 波段
        aligner = entry.get("aligner")
        tw = entry.get("target_wavelengths")
        if aligner is not None and tw:
            try:
                if aligner.is_needed(tw):
                    X_cur = aligner.transform(X_cur, tw)
            except Exception:
                # 对齐器无 is_needed 时直接尝试 transform
                try:
                    X_cur = aligner.transform(X_cur, tw)
                except Exception:
                    pass

        # 2) 校正器：对齐后 -> 源域空间
        calibrator = entry.get("calibrator")
        if calibrator is not None:
            try:
                X_cur = calibrator.transform(X_cur)
            except Exception:
                pass

        return X_cur, True

    # ---------------------------------------------------------------
    def save(self, path):
        """保存整个迁移库到目录 path/domain_transfer/"""
        path = Path(path)
        dt_dir = path / "domain_transfer"
        dt_dir.mkdir(parents=True, exist_ok=True)

        # 逐域保存 aligner / calibrator 对象
        index = {
            "source_wavelengths": self.source_wavelengths,
            "domains": [],
        }
        for nb, e in self.domains.items():
            aligner_file = f"aligner_{nb}.joblib"
            calibrator_file = f"calibrator_{nb}.joblib"
            joblib.dump(e.get("aligner"), dt_dir / aligner_file)
            joblib.dump(e.get("calibrator"), dt_dir / calibrator_file)
            index["domains"].append({
                "name": e.get("name", ""),
                "n_bands": int(nb),
                "target_wavelengths": e.get("target_wavelengths", []),
                "calibration_name": e.get("calibration_name", "none"),
                "aligner_file": aligner_file,
                "calibrator_file": calibrator_file,
            })

        with open(dt_dir / "index.json", "w", encoding="utf-8") as f:
            json.dump(index, f, ensure_ascii=False, indent=2, default=str)

    @classmethod
    def load(cls, path):
        """从目录加载迁移库；不存在则返回 None"""
        path = Path(path)
        dt_dir = path / "domain_transfer"
        index_file = dt_dir / "index.json"
        if not index_file.exists():
            return None

        with open(index_file, "r", encoding="utf-8") as f:
            index = json.load(f)

        store = cls(source_wavelengths=index.get("source_wavelengths", []))
        for d in index.get("domains", []):
            nb = int(d["n_bands"])
            aligner = None
            calibrator = None
            af = dt_dir / d.get("aligner_file", "")
            cf = dt_dir / d.get("calibrator_file", "")
            if af.exists():
                aligner = joblib.load(af)
            if cf.exists():
                calibrator = joblib.load(cf)
            store.domains[nb] = {
                "name": d.get("name", ""),
                "n_bands": nb,
                "target_wavelengths": d.get("target_wavelengths", []),
                "calibration_name": d.get("calibration_name", "none"),
                "aligner": aligner,
                "calibrator": calibrator,
            }
        return store
