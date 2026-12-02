"""Collision-free output path helpers."""
import os
import re
from pathlib import Path
from typing import Iterable, Union


def ensure_unique_output_path(output_path: Union[str, Path]) -> str:
    """Return ``name_001.ext`` instead of overwriting an existing file."""
    if not output_path:
        return str(output_path or "")

    path = Path(output_path)
    suffix = path.suffix or ".xlsx"
    root = path.with_suffix("") if path.suffix else path
    if not path.exists():
        return str(path if path.suffix else path.with_suffix(suffix))

    match = re.match(r"^(.*?)_(\d{3,})$", root.name)
    base = match.group(1) if match else root.name
    number = int(match.group(2)) + 1 if match else 1
    while True:
        candidate = root.parent / f"{base}_{number:03d}{suffix}"
        if not candidate.exists():
            return str(candidate)
        number += 1


def next_numbered_output_path(
    output_dir: Union[str, Path],
    prefix: str,
    extension: str = ".xlsx",
    occupied_extensions: Iterable[str] = (),
) -> str:
    """Return the first unused numbered path for a logical output set."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    normalized_extension = (
        extension if extension.startswith(".") else f".{extension}"
    )
    checked_extensions = [normalized_extension]
    for item in occupied_extensions:
        suffix = item if item.startswith(".") else f".{item}"
        if suffix not in checked_extensions:
            checked_extensions.append(suffix)

    number = 1
    while True:
        stem = f"{prefix}_{number:03d}"
        if not any(
            (directory / f"{stem}{suffix}").exists()
            for suffix in checked_extensions
        ):
            return str(directory / f"{stem}{normalized_extension}")
        number += 1
