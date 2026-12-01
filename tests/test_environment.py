import importlib

import pytest


@pytest.mark.parametrize("module", ["numpy", "matplotlib", "PIL"])
def test_core_dependencies_import(module: str) -> None:
    importlib.import_module(module)


@pytest.mark.dataset
def test_lerobot_dataset_api_available() -> None:
    datasets = pytest.importorskip("lerobot.datasets")
    assert hasattr(datasets, "LeRobotDataset")
    assert hasattr(datasets, "LeRobotDatasetMetadata")
