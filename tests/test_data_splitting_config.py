from utils.schema.data_splitting import DataSplittingConfig


def test_default_loo_groups_baked():
    cfg = DataSplittingConfig()
    assert cfg.loo_groups == {
        "Qom": ["Qom"],
        "Tehran": ["Tehran_1", "Tehran_2"],
        "Iraq": ["Iraq"],
    }


def test_dataset_scope_default_combined():
    assert DataSplittingConfig().dataset_scope == "combined"


def test_fixed_direction_defaults_none():
    cfg = DataSplittingConfig()
    assert cfg.train_datasets is None
    assert cfg.test_datasets is None
