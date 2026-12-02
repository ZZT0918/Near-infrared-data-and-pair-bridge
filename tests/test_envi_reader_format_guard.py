import numpy as np

from core.io.envi_reader import EnviReader
from core.io.image_reader import ImageReader


def _write_packed_u16_fixture(tmp_path):
    rows, bands, cols = 2, 3, 4
    hdr = tmp_path / "packed.hdr"
    data = tmp_path / "packed.raw"
    hdr.write_text(
        "\n".join([
            "ENVI",
            "samples = 4",
            "lines = 2",
            "bands = 3",
            "interleave = bil",
            "data type = 4",
            "byte order = 0",
            "header offset = 0",
            "wavelength = {500, 600, 700}",
        ]),
        encoding="utf-8",
    )

    primary = np.arange(1, rows * bands * cols + 1, dtype=np.uint16)
    secondary = primary + 100
    packed = np.stack([primary, secondary], axis=-1).reshape(rows, bands, cols, 2)
    packed.tofile(data)
    return hdr, data


def test_detects_float_header_with_packed_uint16_data(tmp_path):
    hdr, data = _write_packed_u16_fixture(tmp_path)
    reader = EnviReader()
    reader.read_header(str(hdr))

    issue = reader.inspect_data_file(str(data))

    assert issue is not None
    assert issue["code"] == "packed_u16_float_header"
    assert issue["fallback"] == "packed_u16"


def test_preview_recovers_primary_uint16_lane(tmp_path):
    hdr, data = _write_packed_u16_fixture(tmp_path)
    reader = EnviReader()
    reader.read_header(str(hdr))

    preview = reader.read_preview(str(data), band_index=1)

    expected = np.array(
        [[5, 6, 7, 8], [17, 18, 19, 20]],
        dtype=np.uint16,
    )
    assert preview.dtype == np.uint16
    assert np.array_equal(preview, expected)
    assert reader.last_data_issue is not None


def test_display_normalization_ignores_nan_and_inf():
    image = np.array(
        [[0.01, np.nan], [np.inf, 0.9]],
        dtype=np.float32,
    )

    display = ImageReader.normalize_for_display(image)

    assert display.dtype == np.uint8
    assert display[0, 1] == 0
    assert display[1, 0] == 0
    assert display[1, 1] == 255
