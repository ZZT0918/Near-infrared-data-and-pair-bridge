# -*- mode: python ; coding: utf-8 -*-

from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs


project_dir = Path(SPECPATH)
xgboost_data = collect_data_files("xgboost", includes=["VERSION"])
xgboost_binaries = collect_dynamic_libs("xgboost")
lightgbm_binaries = collect_dynamic_libs("lightgbm")

a = Analysis(
    ["main.py"],
    pathex=[str(project_dir)],
    binaries=xgboost_binaries + lightgbm_binaries,
    datas=[
        (str(project_dir / "config"), "config"),
        (str(project_dir / "resources"), "resources"),
    ] + xgboost_data,
    hiddenimports=[
        "pywt",
        "xgboost",
        "lightgbm",
        "sklearn.ensemble._forest",
        "sklearn.tree._tree",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "PyQt5",
        "PyQt6",
        "PySide2",
        "tkinter",
        "pytest",
        "sphinx",
    ],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="HyperSpec_NIR_System",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
