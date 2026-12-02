"""ENVI header validation and repair helpers."""
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Callable, Optional, Union


ENVI_DATA_TYPE_BYTES = {
    1: 1,   # uint8
    2: 2,   # int16
    3: 4,   # int32
    4: 4,   # float32
    5: 8,   # float64
    6: 8,   # complex64
    9: 16,  # complex128
    12: 2,  # uint16
    13: 4,  # uint32
    14: 8,  # int64
    15: 8,  # uint64
}

_DATA_EXTENSIONS = (
    ".spe", ".raw", ".dat", ".img", ".bin",
    ".hyp", ".bsq", ".bil", ".bip",
)


def _emit(logger, message: str):
    if logger is None:
        return
    if callable(logger):
        logger(message)
    elif hasattr(logger, "info"):
        logger.info(message)


def find_envi_data_file(hdr_path: Union[str, Path]) -> Optional[str]:
    """Find the binary data file paired with an ENVI header."""
    header = Path(hdr_path)
    for extension in _DATA_EXTENSIONS:
        candidate = header.with_suffix(extension)
        if candidate.is_file():
            return str(candidate)

    try:
        for candidate in header.parent.iterdir():
            if (
                candidate.is_file()
                and candidate.stem.lower() == header.stem.lower()
                and candidate.suffix.lower() != ".hdr"
            ):
                return str(candidate)
    except OSError:
        pass
    return None


def _read_int(text: str, key: str, default=None):
    match = re.search(
        rf"(?im)^\s*{re.escape(key)}\s*=\s*(\d+)",
        text,
    )
    return int(match.group(1)) if match else default


def _write_header_atomically(hdr_path: Path, text: str):
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=str(hdr_path.parent),
            prefix=f".{hdr_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_file.write(text)
            temp_name = temp_file.name
        os.replace(temp_name, hdr_path)
        temp_name = None
    finally:
        if temp_name and os.path.exists(temp_name):
            try:
                os.remove(temp_name)
            except OSError:
                pass


def repair_envi_header_if_needed(
    hdr_path: Union[str, Path],
    data_path: Union[str, Path, None] = None,
    logger: Optional[Callable] = None,
) -> str:
    """
    Correct a truncated ENVI header's ``lines`` field.

    The data file size is used as the source of truth. The original header is
    backed up once as ``.bak`` before an in-place atomic replacement. If the
    source cannot be modified, a corrected same-name temporary header is
    returned so reading can continue.
    """
    if not hdr_path:
        return str(hdr_path or "")

    header = Path(hdr_path)
    if not header.is_file():
        return str(header)

    data = Path(data_path) if data_path else None
    if data is None or not data.is_file():
        found = find_envi_data_file(header)
        data = Path(found) if found else None
    if data is None or not data.is_file():
        _emit(logger, f"HDR自动修复跳过：未找到配套数据文件 {header}")
        return str(header)

    try:
        try:
            text = header.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            text = header.read_text(encoding="latin-1")

        samples = _read_int(text, "samples")
        declared_lines = _read_int(text, "lines")
        bands = _read_int(text, "bands")
        data_type = _read_int(text, "data type")
        header_offset = _read_int(text, "header offset", 0) or 0
        bytes_per_sample = ENVI_DATA_TYPE_BYTES.get(data_type)

        if (
            not samples
            or not declared_lines
            or not bands
            or not bytes_per_sample
        ):
            _emit(logger, f"HDR自动修复跳过：头文件关键字段不完整 {header}")
            return str(header)

        data_bytes = data.stat().st_size - header_offset
        bytes_per_line = samples * bands * bytes_per_sample
        if (
            data_bytes <= 0
            or bytes_per_line <= 0
            or data_bytes % bytes_per_line != 0
        ):
            _emit(
                logger,
                f"HDR自动修复跳过：数据大小无法按整行解析 {data}",
            )
            return str(header)

        actual_lines = data_bytes // bytes_per_line
        if actual_lines == declared_lines:
            return str(header)

        new_text, count = re.subn(
            r"(?im)^(\s*lines\s*=\s*)\d+",
            lambda match: match.group(1) + str(actual_lines),
            text,
            count=1,
        )
        if count != 1:
            _emit(logger, f"HDR自动修复跳过：无法定位lines字段 {header}")
            return str(header)

        backup = Path(str(header) + ".bak")
        try:
            if not backup.exists():
                shutil.copy2(header, backup)
            _write_header_atomically(header, new_text)
            _emit(
                logger,
                "HDR已自动修正: "
                f"{header.name}, lines {declared_lines} -> {actual_lines}, "
                f"备份: {backup.name}",
            )
            return str(header)
        except OSError as write_error:
            temp_dir = Path(
                tempfile.mkdtemp(prefix="hyperspec_envi_hdr_")
            )
            temp_header = temp_dir / header.name
            temp_header.write_text(new_text, encoding="utf-8", newline="")
            _emit(
                logger,
                "HDR原文件不可写，已使用临时修正头文件: "
                f"lines {declared_lines} -> {actual_lines}, "
                f"原因: {write_error}",
            )
            return str(temp_header)
    except (OSError, ValueError) as error:
        _emit(logger, f"HDR自动检查失败，继续按原头文件读取: {error}")
        return str(header)
