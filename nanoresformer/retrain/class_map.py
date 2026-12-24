import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


class ClassMapError(ValueError):
    pass


@dataclass(frozen=True)
class ClassMap:
    version: int
    classes: tuple[str, ...]

    def __post_init__(self):
        if not isinstance(self.version, int) or isinstance(self.version, bool) or self.version < 1:
            raise ClassMapError("class-map version must be a positive integer")
        if not self.classes:
            raise ClassMapError("class map must contain at least one class")
        if any(not isinstance(name, str) or not name.strip() for name in self.classes):
            raise ClassMapError("class names must be non-empty strings")
        if len(set(self.classes)) != len(self.classes):
            raise ClassMapError("class names must be unique")

    @classmethod
    def load(cls, path: str) -> "ClassMap":
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Class map not found: {p}")
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ClassMapError(f"invalid classes.json JSON: {exc}") from exc
        if not isinstance(obj, dict) or set(obj) != {"version", "classes"}:
            raise ClassMapError("classes.json must contain exactly 'version' and 'classes'")
        entries = obj["classes"]
        if not isinstance(entries, list):
            raise ClassMapError("'classes' must be a JSON list")
        names = []
        for entry in entries:
            if not isinstance(entry, dict) or set(entry) != {"index", "name"}:
                raise ClassMapError("each class entry must contain exactly 'index' and 'name'")
            index = entry["index"]
            name = entry["name"]
            if not isinstance(index, int) or isinstance(index, bool):
                raise ClassMapError("class index must be an integer")
            if index != len(names):
                raise ClassMapError(f"class indices must be contiguous; got {index}, expected {len(names)}")
            names.append(name)
        return cls(obj["version"], tuple(names))

    def save(self, path: str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": self.version,
            "classes": [{"index": i, "name": name} for i, name in enumerate(self.classes)],
        }
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(p)

    def with_registered(self, labels: Iterable[str]) -> "ClassMap":
        names = list(self.classes)
        unseen = sorted(set(labels) - set(names))
        names.extend(unseen)
        if len(names) == len(self.classes):
            return self
        return ClassMap(self.version + 1, tuple(names))

    def index(self, name: str) -> int:
        try:
            return self.classes.index(name)
        except ValueError as exc:
            raise ClassMapError(f"unknown class name: {name}") from exc

    def name(self, index: int) -> str:
        if index < 0 or index >= len(self.classes):
            raise ClassMapError(f"class index out of range: {index}")
        return self.classes[index]

    def as_dict(self):
        return {"version": self.version, "classes": list(self.classes)}


def load_class_map(path: str) -> ClassMap:
    return ClassMap.load(path)


def save_class_map(path: str, class_map: ClassMap) -> None:
    class_map.save(path)


def register_new_classes(labels: Iterable[str], class_map: ClassMap) -> ClassMap:
    return class_map.with_registered(labels)
