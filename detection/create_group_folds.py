#!/usr/bin/env python3
"""Create deterministic 5-fold YOLO manifests grouped by book."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from pathlib import Path


DATASET_DIR = Path(__file__).absolute().parent / "dataset"
IMAGE_DIR = DATASET_DIR / "images"
LABEL_DIR = DATASET_DIR / "labels"
FOLDS_DIR = DATASET_DIR / "folds"
N_FOLDS = 5
SEED = 20260730


def book_id(stem: str) -> str:
    prefix = stem.split("_", 1)[0]
    for shared_book in ("brsk", "hnsd", "umgy"):
        if prefix.startswith(shared_book):
            return shared_book
    return prefix


def label_features(label_path: Path) -> tuple[int, int, int, int]:
    boxes = tiny = small = large = 0
    for line in label_path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if not fields:
            continue
        area = float(fields[3]) * float(fields[4])
        boxes += 1
        if area < 0.001:
            tiny += 1
        elif area < 0.01:
            small += 1
        else:
            large += 1
    return boxes, tiny, small, large


def objective(
    assignment: list[int],
    features: list[list[int]],
    target_books: list[int],
) -> float:
    totals = [sum(row[j] for row in features) for j in range(len(features[0]))]
    targets = [value / N_FOLDS for value in totals]
    fold_values = [[0] * len(totals) for _ in range(N_FOLDS)]
    fold_books = [0] * N_FOLDS
    for group_index, fold_index in enumerate(assignment):
        fold_books[fold_index] += 1
        for j, value in enumerate(features[group_index]):
            fold_values[fold_index][j] += value

    score = 0.0
    for fold_index in range(N_FOLDS):
        if fold_books[fold_index] != target_books[fold_index]:
            return math.inf
        for j, target in enumerate(targets):
            if target:
                weight = 8.0 if j == 0 else 1.0
                score += weight * ((fold_values[fold_index][j] - target) / target) ** 2
    return score


def balanced_assignment(groups: list[str], features: list[list[int]]) -> list[int]:
    rng = random.Random(SEED)
    target_books = [9, 9, 9, 9, 8]
    indices = list(range(len(groups)))
    rng.shuffle(indices)
    assignment = [0] * len(groups)
    offset = 0
    for fold_index, count in enumerate(target_books):
        for group_index in indices[offset : offset + count]:
            assignment[group_index] = fold_index
        offset += count

    score = objective(assignment, features, target_books)
    best_score, best = score, assignment.copy()
    temperature = 0.05
    for step in range(500_000):
        left, right = rng.sample(range(len(groups)), 2)
        if assignment[left] == assignment[right]:
            continue
        assignment[left], assignment[right] = assignment[right], assignment[left]
        candidate = objective(assignment, features, target_books)
        current_temperature = temperature * (1 - step / 500_000) + 1e-8
        accept = candidate < score or rng.random() < math.exp(
            min(0.0, (score - candidate) / current_temperature)
        )
        if accept:
            score = candidate
            if score < best_score:
                best_score, best = score, assignment.copy()
        else:
            assignment[left], assignment[right] = assignment[right], assignment[left]
    return best


def main() -> None:
    images = sorted(IMAGE_DIR.glob("*.jpg"))
    labels = sorted(LABEL_DIR.glob("*.txt"))
    image_by_stem = {path.stem: path for path in images}
    label_by_stem = {path.stem: path for path in labels}
    if image_by_stem.keys() != label_by_stem.keys():
        missing_labels = sorted(image_by_stem.keys() - label_by_stem.keys())
        missing_images = sorted(label_by_stem.keys() - image_by_stem.keys())
        raise RuntimeError(
            f"Unpaired data: missing labels={missing_labels[:5]}, "
            f"missing images={missing_images[:5]}"
        )

    group_images: dict[str, list[Path]] = defaultdict(list)
    group_features: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0, 0])
    for stem, image_path in image_by_stem.items():
        group = book_id(stem)
        group_images[group].append(image_path.absolute())
        box_features = label_features(label_by_stem[stem])
        group_features[group][0] += 1
        for j, value in enumerate(box_features, start=1):
            group_features[group][j] += value

    groups = sorted(group_images)
    if len(groups) != 44:
        raise RuntimeError(f"Expected 44 book groups, found {len(groups)}")
    features = [group_features[group] for group in groups]
    assignment = balanced_assignment(groups, features)

    all_images = set(images_path for paths in group_images.values() for images_path in paths)
    FOLDS_DIR.mkdir(parents=True, exist_ok=True)
    for fold_index in range(N_FOLDS):
        fold_dir = FOLDS_DIR / f"fold{fold_index}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        val_groups = {
            groups[group_index]
            for group_index, assigned_fold in enumerate(assignment)
            if assigned_fold == fold_index
        }
        val_images = sorted(
            image for group in val_groups for image in group_images[group]
        )
        train_images = sorted(all_images - set(val_images))
        (fold_dir / "train.txt").write_text(
            "".join(f"{path}\n" for path in train_images), encoding="utf-8"
        )
        (fold_dir / "val.txt").write_text(
            "".join(f"{path}\n" for path in val_images), encoding="utf-8"
        )
        (fold_dir / "data.yaml").write_text(
            "path: " + str(DATASET_DIR.absolute()) + "\n"
            f"train: folds/fold{fold_index}/train.txt\n"
            f"val: folds/fold{fold_index}/val.txt\n\n"
            "names:\n"
            "  0: text\n",
            encoding="utf-8",
        )
        (fold_dir / "val_books.txt").write_text(
            "".join(f"{group}\n" for group in sorted(val_groups)), encoding="utf-8"
        )

    print(f"Created {N_FOLDS} folds from {len(groups)} books and {len(images)} samples.")
    for fold_index in range(N_FOLDS):
        fold_dir = FOLDS_DIR / f"fold{fold_index}"
        train_count = len((fold_dir / "train.txt").read_text().splitlines())
        val_count = len((fold_dir / "val.txt").read_text().splitlines())
        books = (fold_dir / "val_books.txt").read_text().splitlines()
        print(
            f"fold{fold_index}: train={train_count}, val={val_count}, "
            f"val_books={len(books)} ({', '.join(books)})"
        )


if __name__ == "__main__":
    main()
