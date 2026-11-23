from data_loading import pipeline
from utils.schema.data_download import DatasetConfig

QOM = DatasetConfig(dataset_id="96jwzrp7fd", name="Qom", version=1)
TEHRAN = DatasetConfig(dataset_id="9frgkybxhn", name="Tehran_1", version=1)
DATASETS = [QOM, TEHRAN]


def test_normalize_selection_none_returns_all():
    assert pipeline.normalize_selection(None, DATASETS) == DATASETS


def test_normalize_selection_single_name():
    assert pipeline.normalize_selection("Qom", DATASETS) == [QOM]


def test_normalize_selection_list_of_names():
    assert pipeline.normalize_selection(["Qom", "Tehran_1"], DATASETS) == DATASETS


def test_normalize_selection_skips_unknown_name(caplog):
    assert pipeline.normalize_selection("Nope", DATASETS) == []
    assert "Unknown dataset name" in caplog.text
