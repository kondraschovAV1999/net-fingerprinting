from utils.schema.data_splitting import DataSplittingConfig


def test_default_loo_groups_baked():
    cfg = DataSplittingConfig()
    assert cfg.loo_groups == {
        "Qom": ["Qom"],
        "Tehran": ["Tehran_1", "Tehran_2"],
        "Iraq": ["Iraq"],
    }


def test_strategy_default():
    assert DataSplittingConfig().strategy == "default"


def test_datasets_default_none():
    assert DataSplittingConfig().datasets is None


def test_fixed_direction_defaults_none():
    cfg = DataSplittingConfig()
    assert cfg.train_datasets is None
    assert cfg.test_datasets is None
