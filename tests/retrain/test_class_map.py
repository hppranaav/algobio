import json

import pytest

from nanoresformer.retrain.class_map import ClassMap, ClassMapError


def test_class_map_appends_without_reordering(tmp_path):
    original = ClassMap(1, ("no gene", "blaSHV"))
    grown = original.with_registered(["aac(6')-Ib", "blaSHV"])
    assert grown.classes == ("no gene", "blaSHV", "aac(6')-Ib")
    path = tmp_path / "classes.json"
    grown.save(str(path))
    assert ClassMap.load(str(path)) == grown


@pytest.mark.parametrize("entries", [
    [{"index": 1, "name": "a"}],
    [{"index": 0, "name": "a"}, {"index": 1, "name": "a"}],
    [{"index": 0, "name": ""}],
])
def test_class_map_rejects_inconsistent_entries(tmp_path, entries):
    path = tmp_path / "classes.json"
    path.write_text(json.dumps({"version": 1, "classes": entries}))
    with pytest.raises(ClassMapError):
        ClassMap.load(str(path))


def test_class_map_rejects_invalid_top_level(tmp_path):
    path = tmp_path / "classes.json"
    path.write_text("[]")
    with pytest.raises(ClassMapError):
        ClassMap.load(str(path))
