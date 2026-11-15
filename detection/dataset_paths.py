import hashlib
from pathlib import Path


def prepare_dataset(data_file):
    import yaml

    source = Path(data_file).expanduser().resolve()
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data.get("train") or not data.get("val"):
        raise ValueError(f"Expected train and val splits in {source}")
    root = Path(data.get("path") or source.parent).expanduser()
    if not root.is_absolute():
        root = source.parent / root
    root = root.resolve()
    identifier = hashlib.sha256(str(source).encode()).hexdigest()[:16]
    runtime = Path(__file__).resolve().parent / ".runtime_datasets" / identifier
    runtime.mkdir(parents=True, exist_ok=True)

    def resolve_split(value, split, index):
        path = Path(value).expanduser()
        path = (root / path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Dataset split does not exist: {path}")
        if path.suffix.lower() != ".txt":
            return str(path)
        images = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            image = Path(line).expanduser()
            image = ((path.parent if line.startswith("./") else root) / image).resolve()
            if not image.is_file():
                raise FileNotFoundError(f"Dataset image does not exist: {image}")
            images.append(str(image))
        if not images:
            raise ValueError(f"Empty image list: {path}")
        resolved = runtime / f"{split}_{index}.txt"
        resolved.write_text("".join(f"{image}\n" for image in images), encoding="utf-8")
        return str(resolved)

    for split in ("train", "val", "test", "minival"):
        if data.get(split):
            value = data[split]
            data[split] = (
                [resolve_split(item, split, index) for index, item in enumerate(value)]
                if isinstance(value, list) else resolve_split(value, split, 0)
            )
    data["path"] = str(root)
    resolved_yaml = runtime / "data.yaml"
    resolved_yaml.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return str(resolved_yaml)
