"""2-level Vehicle Species Taxonomy loader and dataset label mapper."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml


@dataclass(frozen=True)
class CoarseClass:
    class_id: int
    name: str
    color_bgr: Tuple[int, int, int]
    fine_species: Tuple[str, ...]


class Taxonomy:
    """Manages Coarse (YOLO-OBB) <-> Fine-grained (Classifier) class hierarchy."""

    def __init__(
        self,
        coarse_classes: Dict[int, CoarseClass],
        dataset_mappings: Dict[str, Dict[str, Dict[str, Optional[str]]]],
    ) -> None:
        self.coarse_classes = coarse_classes
        self.dataset_mappings = dataset_mappings

        self.coarse_name_to_id: Dict[str, int] = {
            c.name: cid for cid, c in coarse_classes.items()
        }
        self.fine_species_list: List[str] = []
        self.fine_to_coarse: Dict[str, str] = {}
        for cid in sorted(coarse_classes.keys()):
            coarse = coarse_classes[cid]
            for sp in coarse.fine_species:
                if sp in self.fine_to_coarse:
                    raise ValueError(f"Duplicate fine-grained species: {sp}")
                self.fine_species_list.append(sp)
                self.fine_to_coarse[sp] = coarse.name

        self.fine_to_idx: Dict[str, int] = {
            sp: idx for idx, sp in enumerate(self.fine_species_list)
        }

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Taxonomy":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        coarse_classes: Dict[int, CoarseClass] = {}
        for cid_raw, entry in raw["coarse_classes"].items():
            cid = int(cid_raw)
            color = tuple(int(v) for v in entry["color_bgr"])
            if len(color) != 3:
                raise ValueError(f"color_bgr must have 3 values for class {cid}")
            coarse_classes[cid] = CoarseClass(
                class_id=cid,
                name=str(entry["name"]),
                color_bgr=(color[0], color[1], color[2]),
                fine_species=tuple(str(s) for s in entry["fine_species"]),
            )

        dataset_mappings = raw.get("dataset_mappings", {})
        return cls(coarse_classes=coarse_classes, dataset_mappings=dataset_mappings)

    @property
    def num_coarse(self) -> int:
        return len(self.coarse_classes)

    @property
    def num_fine(self) -> int:
        return len(self.fine_species_list)

    def coarse_name(self, coarse_id: int) -> str:
        return self.coarse_classes[coarse_id].name

    def coarse_color(self, coarse_id: int) -> Tuple[int, int, int]:
        return self.coarse_classes[coarse_id].color_bgr

    def fine_species_for_coarse(self, coarse_name: str) -> Tuple[str, ...]:
        cid = self.coarse_name_to_id[coarse_name]
        return self.coarse_classes[cid].fine_species

    def map_dataset_label(
        self, dataset_name: str, raw_label: str
    ) -> Optional[Tuple[int, str, Optional[str]]]:
        """Map an external dataset label to (coarse_id, coarse_name, fine_species)."""
        ds = self.dataset_mappings.get(dataset_name.lower())
        if ds is None:
            raise KeyError(f"Unknown dataset mapping: {dataset_name}")

        key = raw_label.strip().lower()
        mapping = ds.get(key)
        if mapping is None:
            return None

        coarse_name = mapping["coarse"]
        if coarse_name is None or coarse_name not in self.coarse_name_to_id:
            return None

        fine_name = mapping.get("fine")
        if fine_name is not None and fine_name not in self.fine_to_idx:
            raise ValueError(
                f"Mapped fine species '{fine_name}' not in taxonomy fine_species"
            )
        return self.coarse_name_to_id[coarse_name], coarse_name, fine_name
