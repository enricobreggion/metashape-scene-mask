"""User-facing groups mapped to classes of the single ADE20K checkpoint."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


@dataclass(frozen=True)
class Category:
    key: str
    title: str
    labels: tuple[str, ...]
    description: str


CATEGORIES = (
    Category(
        "vegetation",
        "Vegetation",
        ("tree", "plant", "palm"),
        "Trees, plants and palms. Grass and flowers are optional below.",
    ),
    Category("people", "People", ("person",), "People, including partially visible pedestrians."),
    Category("cars", "Cars & vans", ("car", "van"), "Cars and vans."),
    Category("large_vehicles", "Buses & trucks", ("bus", "truck"), "Buses and trucks."),
    Category(
        "bicycles_motorcycles",
        "Bicycles & motorcycles",
        ("bicycle", "minibike"),
        "Bicycles and the model's minibike/motorcycle class.",
    ),
    Category(
        "streetlights",
        "Streetlights",
        ("streetlight",),
        "Street-light fixtures and their supports as recognized by the model.",
    ),
    Category(
        "poles", "Poles", ("pole",), "General poles. Fine wires and cables are not a model class."
    ),
    Category(
        "signs_signals",
        "Signs & traffic lights",
        ("signboard", "traffic light", "bulletin board", "trade name"),
        "Signs, notice boards, advertising signs and traffic lights.",
    ),
    Category(
        "animals",
        "Animals",
        ("animal",),
        "The model's general animal class; no species-specific detector.",
    ),
    Category("boats", "Boats & ships", ("boat", "ship"), "Boats and ships."),
    Category("bins", "Waste bins", ("ashcan",), "The model's ashcan / waste-bin class."),
    Category(
        "buildings",
        "Buildings",
        ("building", "house", "skyscraper", "hovel"),
        "Buildings, houses, skyscrapers and small shelters. Walls, columns, windows and doors are separate selections.",
    ),
    Category(
        "walls_columns",
        "Walls & columns",
        ("wall", "column"),
        "Walls and columns, including architectural surfaces.",
    ),
    Category(
        "windows_doors",
        "Windows & doors",
        ("windowpane", "door", "screen door"),
        "Windowpanes, doors and screen doors. No separate roof class is available.",
    ),
    Category(
        "fences_railings",
        "Fences & railings",
        ("fence", "railing", "bannister"),
        "Fences, railings and bannisters.",
    ),
    Category("sky", "Sky", ("sky",), "Sky and its visible regions behind objects."),
    Category(
        "water",
        "Water",
        ("water", "sea", "river", "lake", "waterfall", "swimming pool"),
        "Water, sea, rivers, lakes, waterfalls and swimming pools.",
    ),
    Category(
        "awnings_tents",
        "Awnings & tents",
        ("awning", "canopy", "tent"),
        "Awnings, canopies and tents; these may also be permanent architectural elements.",
    ),
)
CATEGORY_BY_KEY = {category.key: category for category in CATEGORIES}
DEFAULT_CATEGORIES = ("vegetation",)

LABEL_MAP = {
    int(key): label.strip().lower()
    for key, label in json.loads(
        Path(__file__).with_name("labels.json").read_text(encoding="utf-8")
    ).items()
}
ALL_LABELS = frozenset(LABEL_MAP.values())


@dataclass(frozen=True)
class SemanticGroup:
    title: str
    children: tuple


SEMANTIC_GROUPS = (
    SemanticGroup("Vegetation", ("tree", "plant", "palm", "grass", "flower")),
    SemanticGroup(
        "Buildings & parts",
        (
            SemanticGroup("Building types", ("building", "house", "skyscraper", "hovel")),
            SemanticGroup("Walls & columns", ("wall", "column")),
            SemanticGroup("Windows & doors", ("windowpane", "door", "screen door")),
            SemanticGroup("Awnings & canopies", ("awning", "canopy")),
        ),
    ),
    SemanticGroup(
        "Vehicles",
        (
            SemanticGroup("Road vehicles", ("car", "van", "bus", "truck")),
            SemanticGroup("Bicycles & motorcycles", ("bicycle", "minibike")),
            SemanticGroup("Boats & ships", ("boat", "ship")),
            "airplane",
        ),
    ),
    SemanticGroup("People & animals", ("person", "animal")),
    SemanticGroup(
        "Street objects & fences",
        (
            SemanticGroup("Lights & supports", ("streetlight", "pole", "traffic light")),
            SemanticGroup("Signs", ("signboard", "bulletin board", "trade name")),
            SemanticGroup("Fences & railings", ("fence", "railing", "bannister")),
            "ashcan",
            "bench",
            "flag",
        ),
    ),
    SemanticGroup(
        "Sky, ground & water",
        (
            "sky",
            SemanticGroup("Water", ("water", "sea", "river", "lake", "waterfall", "swimming pool")),
            SemanticGroup(
                "Ground & landscape",
                (
                    "earth",
                    "road",
                    "sidewalk",
                    "field",
                    "mountain",
                    "land",
                    "hill",
                    "rock",
                    "sand",
                    "runway",
                    "dirt track",
                    "path",
                ),
            ),
        ),
    ),
    SemanticGroup("Temporary objects", ("tent", "bag", "box", "barrel", "basket")),
)


def group_labels(group: SemanticGroup) -> set[str]:
    result = set()
    for child in group.children:
        result.update(group_labels(child) if isinstance(child, SemanticGroup) else {child})
    return result


_primary_labels = set().union(*(group_labels(group) for group in SEMANTIC_GROUPS))
SEMANTIC_GROUPS += (
    SemanticGroup("Other model classes (advanced)", tuple(sorted(ALL_LABELS - _primary_labels))),
)


def class_ids_for_labels(id_to_label: Mapping, labels) -> list[int]:
    wanted = set(labels)
    available = {label.strip().lower() for label in id_to_label.values()}
    missing = wanted - available
    if missing:
        raise ValueError("Checkpoint is missing classes: " + ", ".join(sorted(missing)))
    return [int(key) for key, label in id_to_label.items() if label.strip().lower() in wanted]


def selected_labels(categories: tuple[str, ...], mask_grass: bool, mask_flowers: bool) -> set[str]:
    labels = {label for key in categories for label in CATEGORY_BY_KEY[key].labels}
    if "vegetation" in categories:
        if mask_grass:
            labels.add("grass")
        if mask_flowers:
            labels.add("flower")
    return labels


def selected_class_ids(
    id_to_label: Mapping, categories: tuple[str, ...], mask_grass: bool, mask_flowers: bool
) -> list[int]:
    wanted = selected_labels(categories, mask_grass, mask_flowers)
    available = {label.strip().lower() for label in id_to_label.values()}
    missing = wanted - available
    if missing:
        raise ValueError(
            "The checkpoint is missing selected classes: " + ", ".join(sorted(missing))
        )
    # Keep the checkpoint's order: vegetation-only arithmetic remains unchanged.
    return [int(key) for key, label in id_to_label.items() if label.strip().lower() in wanted]
