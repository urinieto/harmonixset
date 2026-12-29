from validate_dataset import validate


def test_dataset_has_no_errors():
    errors, _ = validate()
    assert errors == []
