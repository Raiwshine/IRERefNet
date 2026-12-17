"""Resolve local dataset paths without depending on Ultralytics' global datasets_dir."""

import hashlib
from pathlib import Path

import yaml


def prepare_data(config: Path, root: Path | None, project: Path, split: str) -> Path:
    """Write a reusable, resolved data YAML for all workers and the final validator."""
    config = config.resolve(strict=True)
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    if "download" in data:
        raise ValueError("Please use a local dataset YAML without a download directive.")
    if data.get("channels") != 6:
        raise ValueError("Paired RGB-IR data requires channels: 6.")
    base = root.expanduser() if root is not None else config.parent / Path(data["path"]).expanduser()
    data["path"] = str(base.resolve())
    required = ("train", "val") if split == "train" else (split,)
    for subset in required:
        for key in (subset, f"{subset}_ir"):
            directory = base / data[key]
            if not directory.is_dir():
                raise FileNotFoundError(
                    f"Missing {key} directory {directory}. Set --root to the dataset root."
                )
    # Ultralytics checks for a validation folder even for test-only datasets.
    if split == "test":
        data["val"], data["val_ir"] = data["test"], data["test_ir"]
    text = yaml.safe_dump(data, allow_unicode=True, sort_keys=False)
    digest = hashlib.sha256(text.encode()).hexdigest()[:12]
    path = project.resolve() / ".configs" / f"data-{digest}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")
    return path
