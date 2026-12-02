import numpy as np

from core.extraction.spectrum_extractor import SpectrumExtractor
from core.io.envi_header import repair_envi_header_if_needed
from core.io.envi_reader import EnviReader
from core.io.writer import DataWriter


def _write_bil_fixture(tmp_path, declared_lines=99):
    rows, bands, cols = 3, 2, 4
    hdr = tmp_path / "sample.hdr"
    data = tmp_path / "sample.raw"
    hdr.write_text(
        "\n".join([
            "ENVI",
            "samples = 4",
            f"lines = {declared_lines}",
            "bands = 2",
            "interleave = bil",
            "data type = 4",
            "byte order = 0",
            "header offset = 0",
            "wavelength = {500, 600}",
        ]),
        encoding="utf-8",
    )
    values = np.arange(
        rows * bands * cols,
        dtype=np.float32,
    ).reshape(rows, bands, cols)
    values.tofile(data)
    return hdr, data, values


def test_repairs_truncated_header_and_keeps_backup(tmp_path):
    hdr, data, _values = _write_bil_fixture(tmp_path)
    original = hdr.read_text(encoding="utf-8")

    effective = repair_envi_header_if_needed(hdr, data)

    assert effective == str(hdr)
    assert "lines = 3" in hdr.read_text(encoding="utf-8")
    backup = tmp_path / "sample.hdr.bak"
    assert backup.exists()
    assert backup.read_text(encoding="utf-8") == original


def test_bil_memmap_returns_hwc_values_without_copy(tmp_path):
    hdr, data, values = _write_bil_fixture(tmp_path, declared_lines=3)
    reader = EnviReader()
    reader.read_header(str(hdr), data_path=str(data))

    cube = reader.open_cube_memmap(str(data))
    try:
        expected = values.transpose(0, 2, 1)
        assert isinstance(cube, np.memmap)
        assert cube.shape == (3, 4, 2)
        assert np.array_equal(cube, expected)
    finally:
        reader.close_cube_memmap(cube)


def test_chunked_masked_extraction_matches_direct_mean():
    rng = np.random.default_rng(7)
    cube = rng.normal(size=(9, 11, 6)).astype(np.float32)
    labeled = np.zeros((9, 11), dtype=np.int32)
    labeled[1:7, 2:9] = 1
    labeled[4:9, 7:11] = 2
    props = [
        {"sorted_id": 1, "centroid": (3.5, 5.0)},
        {"sorted_id": 2, "centroid": (6.0, 8.5)},
    ]

    spectra = SpectrumExtractor(chunk_rows=2).extract(cube, labeled, props)

    expected_1 = cube[labeled == 1].mean(axis=0)
    expected_2 = cube[labeled == 2].mean(axis=0)
    assert np.allclose(spectra[0], expected_1)
    assert np.allclose(spectra[1], expected_2)


def test_repeated_extraction_writes_numbered_tables(tmp_path):
    spectra = np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32)

    first = DataWriter.write_extraction_result(
        ["jz", "jz"],
        ["a", "b"],
        [1, 2],
        spectra,
        [500.0, 600.0],
        str(tmp_path),
    )
    second = DataWriter.write_extraction_result(
        ["jz", "jz"],
        ["a", "b"],
        [1, 2],
        spectra,
        [500.0, 600.0],
        str(tmp_path),
    )

    assert first.attrs["excel_path"].endswith("extraction_result_001.xlsx")
    assert first.attrs["csv_path"].endswith("extraction_result_001.csv")
    assert second.attrs["excel_path"].endswith("extraction_result_002.xlsx")
    assert second.attrs["csv_path"].endswith("extraction_result_002.csv")
    assert len(list(tmp_path.glob("extraction_result_*"))) == 4
