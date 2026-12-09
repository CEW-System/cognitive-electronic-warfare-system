import numpy as np
import pytest

from stream_bridge import is_csv_iq_file, load_iq_file


def test_csv_replay_uses_iq_columns_when_sample_index_is_present(tmp_path):
    capture = tmp_path / "capture.csv"
    capture.write_text("sample,i,q\n0,1.5,-2.0\n1,3.0,4.0\n")

    iq = load_iq_file(capture)

    np.testing.assert_array_equal(iq, np.array([1.5 - 2j, 3 + 4j], dtype=np.complex64))
    assert is_csv_iq_file(capture)


def test_csv_replay_accepts_headerless_iq_values(tmp_path):
    capture = tmp_path / "capture.csv"
    capture.write_text("1,2\n3,4\n")

    iq = load_iq_file(capture)

    np.testing.assert_array_equal(iq, np.array([1 + 2j, 3 + 4j], dtype=np.complex64))
    assert is_csv_iq_file(capture)


def test_csv_replay_rejects_feature_dataset_csv(tmp_path):
    capture = tmp_path / "features.csv"
    capture.write_text("mean_power,label\n0.5,1\n")

    assert not is_csv_iq_file(capture)
    with pytest.raises(ValueError, match="I,Q columns"):
        load_iq_file(capture)


def test_bin_replay_decodes_interleaved_rtlsdr_unsigned_iq(tmp_path):
    capture = tmp_path / "capture.bin"
    capture.write_bytes(bytes([127, 128, 255, 0]))

    iq = load_iq_file(capture)

    expected = np.array([-0.5 / 127.5 + 0.5j / 127.5, 127.5 / 127.5 - 127.5j / 127.5], dtype=np.complex64)
    np.testing.assert_array_equal(iq, expected)
