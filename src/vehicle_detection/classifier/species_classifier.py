"""Fine-grained species classifier backends and Track-Level Temporal Voting."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from vehicle_detection.taxonomy import Taxonomy
from vehicle_detection.types import SpeciesDecision

MAX_CLASSIFIER_BATCH_SIZE = 32


def _clamp_batch_size(value: int) -> int:
    return max(1, min(MAX_CLASSIFIER_BATCH_SIZE, int(value)))


class BaseSpeciesClassifier(ABC):
    """Abstract interface for fine-grained vehicle species classifiers."""

    @abstractmethod
    def predict_probs(
        self, crop_bgr: np.ndarray, coarse_name: Optional[str] = None
    ) -> Dict[str, float]:
        """Return probability distribution over fine-grained species names."""

    def predict_probs_batch(
        self,
        crops_bgr: List[np.ndarray],
        coarse_names: Optional[List[Optional[str]]] = None,
    ) -> List[Dict[str, float]]:
        """Return per-crop probability distributions.

        Backends that support true batching should override this method; the
        default preserves per-crop behaviour for simpler implementations.
        """
        names = coarse_names or [None] * len(crops_bgr)
        return [
            self.predict_probs(crop, coarse_name=name)
            for crop, name in zip(crops_bgr, names)
        ]


class TimmSpeciesClassifier(BaseSpeciesClassifier):
    """timm-backed fine-grained classifier (ConvNeXt / EfficientNet / etc.)."""

    def __init__(
        self,
        taxonomy: Taxonomy,
        model_name: str = "convnext_tiny",
        weights: Optional[str | Path] = None,
        input_size: int = 128,
        device: str = "auto",
        half: bool = False,
        max_batch_size: int = MAX_CLASSIFIER_BATCH_SIZE,
    ) -> None:
        try:
            import timm
            import torch
        except ImportError as exc:
            raise ImportError(
                "torch and timm are required for TimmSpeciesClassifier. "
                "Install with: pip install -e '.[ml]'"
            ) from exc

        self._torch = torch
        self.taxonomy = taxonomy
        self.input_size = input_size
        self.max_batch_size = _clamp_batch_size(max_batch_size)
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.use_amp = bool(half) and self.device.type == "cuda"

        self.class_names = list(taxonomy.fine_species_list)
        state_dict = None
        if weights is not None:
            state = torch.load(str(weights), map_location=self.device)
            if isinstance(state, dict) and "state_dict" in state:
                state_dict = state["state_dict"]
                if "classes" in state and state["classes"]:
                    self.class_names = [str(c) for c in state["classes"]]
            else:
                state_dict = state

        self.model = timm.create_model(
            model_name, pretrained=weights is None, num_classes=len(self.class_names)
        )
        if state_dict is not None:
            self.model.load_state_dict(state_dict)

        self.model.to(self.device)
        self.model.eval()

    def _preprocess_crop(self, crop_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[0] != self.input_size or rgb.shape[1] != self.input_size:
            rgb = cv2.resize(
                rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR
            )
        arr = rgb.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        return ((arr - mean) / std).transpose(2, 0, 1)

    def predict_probs(
        self, crop_bgr: np.ndarray, coarse_name: Optional[str] = None
    ) -> Dict[str, float]:
        return self.predict_probs_batch([crop_bgr], coarse_names=[coarse_name])[0]

    def predict_probs_batch(
        self,
        crops_bgr: List[np.ndarray],
        coarse_names: Optional[List[Optional[str]]] = None,
    ) -> List[Dict[str, float]]:
        """Run batched inference over crops, chunked by `max_batch_size`.

        `coarse_names` is accepted for interface compatibility; temporal voting
        applies the coarse-group restriction after probabilities are produced.
        """
        if not crops_bgr:
            return []

        results: List[Dict[str, float]] = []
        for start in range(0, len(crops_bgr), self.max_batch_size):
            chunk = crops_bgr[start : start + self.max_batch_size]
            batch_np = np.stack([self._preprocess_crop(c) for c in chunk], axis=0)
            tensor = self._torch.from_numpy(batch_np).to(self.device, non_blocking=True)
            with self._torch.inference_mode():
                if self.use_amp:
                    with self._torch.amp.autocast("cuda", dtype=self._torch.float16):
                        logits = self.model(tensor)
                else:
                    logits = self.model(tensor)
                probs_batch = self._torch.softmax(logits.float(), dim=-1).cpu().numpy()

            for probs in probs_batch:
                results.append(
                    {sp: float(probs[idx]) for idx, sp in enumerate(self.class_names)}
                )
        return results


class MockSpeciesClassifier(BaseSpeciesClassifier):
    """Deterministic mock classifier that assigns high probability to the primary
    species of the detected coarse group. Useful for pipeline smoke tests."""

    def __init__(self, taxonomy: Taxonomy) -> None:
        self.taxonomy = taxonomy

    def predict_probs(
        self, crop_bgr: np.ndarray, coarse_name: Optional[str] = None
    ) -> Dict[str, float]:
        species_list = self.taxonomy.fine_species_list
        probs = {sp: 0.01 for sp in species_list}

        if coarse_name and coarse_name in self.taxonomy.coarse_name_to_id:
            candidates = self.taxonomy.fine_species_for_coarse(coarse_name)
            if candidates:
                probs[candidates[0]] = 0.85
                for extra in candidates[1:]:
                    probs[extra] = 0.05

        total = sum(probs.values())
        return {k: v / total for k, v in probs.items()}


@dataclass
class _TrackVoteMemory:
    coarse_name: str
    ema_probs: Dict[str, float] = field(default_factory=dict)
    votes: int = 0
    last_classified_frame: int = -10_000


class TemporalVotingAggregator:
    """Aggregates per-frame classifier probabilities per Track ID using EMA voting.

    Prevents label flickering across drone frames and gracefully falls back to the
    Coarse class until sufficient high-confidence observations accumulate.
    """

    def __init__(
        self,
        taxonomy: Taxonomy,
        ema_alpha: float = 0.35,
        min_votes: int = 2,
        confidence_threshold: float = 0.55,
        restrict_to_coarse: bool = True,
        interval_frames: int = 5,
    ) -> None:
        self.taxonomy = taxonomy
        self.ema_alpha = ema_alpha
        self.min_votes = min_votes
        self.confidence_threshold = confidence_threshold
        self.restrict_to_coarse = restrict_to_coarse
        self.interval_frames = max(1, interval_frames)
        self._tracks: Dict[int, _TrackVoteMemory] = {}

    def reset(self) -> None:
        """Clear per-track voting memory between independent videos."""
        self._tracks.clear()

    def should_classify(self, track_id: Optional[int], frame_idx: int) -> bool:
        if track_id is None:
            return False
        mem = self._tracks.get(track_id)
        if mem is None:
            return True
        return (frame_idx - mem.last_classified_frame) >= self.interval_frames

    def update(
        self,
        track_id: int,
        coarse_name: str,
        probs: Dict[str, float],
        frame_idx: int,
        quality_weight: float = 1.0,
    ) -> SpeciesDecision:
        filtered = self._filter_probs(probs, coarse_name)
        mem = self._tracks.get(track_id)
        if mem is None:
            mem = _TrackVoteMemory(coarse_name=coarse_name)
            self._tracks[track_id] = mem

        mem.coarse_name = coarse_name
        mem.last_classified_frame = frame_idx

        if not filtered:
            return self.get_decision(track_id, coarse_name)

        eff_alpha = min(1.0, max(0.05, self.ema_alpha * quality_weight))
        if mem.votes == 0:
            mem.ema_probs = dict(filtered)
        else:
            all_keys = set(mem.ema_probs.keys()) | set(filtered.keys())
            updated: Dict[str, float] = {}
            for k in all_keys:
                prev = mem.ema_probs.get(k, 0.0)
                curr = filtered.get(k, 0.0)
                updated[k] = (1.0 - eff_alpha) * prev + eff_alpha * curr
            norm = sum(updated.values()) or 1.0
            mem.ema_probs = {k: v / norm for k, v in updated.items()}

        mem.votes += 1
        return self.get_decision(track_id, coarse_name)

    def get_decision(
        self, track_id: Optional[int], coarse_name: str
    ) -> SpeciesDecision:
        if track_id is None or track_id not in self._tracks:
            return SpeciesDecision(
                coarse_name=coarse_name,
                fine_species=None,
                confidence=0.0,
                votes=0,
                is_locked=False,
            )

        mem = self._tracks[track_id]
        if not mem.ema_probs:
            return SpeciesDecision(
                coarse_name=coarse_name,
                fine_species=None,
                confidence=0.0,
                votes=mem.votes,
                is_locked=False,
            )

        best_sp, best_conf = max(mem.ema_probs.items(), key=lambda kv: kv[1])
        is_locked = (
            mem.votes >= self.min_votes and best_conf >= self.confidence_threshold
        )
        resolved_coarse = (
            self.taxonomy.fine_to_coarse.get(best_sp, coarse_name)
            if is_locked
            else coarse_name
        )
        return SpeciesDecision(
            coarse_name=resolved_coarse,
            fine_species=best_sp if is_locked else None,
            confidence=float(best_conf),
            votes=mem.votes,
            is_locked=is_locked,
        )

    def _filter_probs(
        self, probs: Dict[str, float], coarse_name: str
    ) -> Dict[str, float]:
        if (
            self.restrict_to_coarse
            and coarse_name in self.taxonomy.coarse_name_to_id
        ):
            allowed = set(self.taxonomy.fine_species_for_coarse(coarse_name))
            subset = {k: v for k, v in probs.items() if k in allowed}
        else:
            subset = dict(probs)

        total = sum(subset.values())
        if total <= 0.0:
            return {}
        return {k: v / total for k, v in subset.items()}


def build_classifier(
    cfg: Dict[str, Any], taxonomy: Taxonomy
) -> Optional[BaseSpeciesClassifier]:
    if not cfg.get("enabled", True):
        return None
    backend = str(cfg.get("backend", "mock")).lower()
    if backend == "mock":
        return MockSpeciesClassifier(taxonomy=taxonomy)
    if backend == "timm":
        return TimmSpeciesClassifier(
            taxonomy=taxonomy,
            model_name=str(cfg.get("model_name", "convnext_tiny")),
            weights=cfg.get("weights"),
            input_size=int(cfg.get("input_size", 128)),
            device=str(cfg.get("device", "auto")),
            half=bool(cfg.get("half", False)),
            max_batch_size=int(cfg.get("max_batch_size", MAX_CLASSIFIER_BATCH_SIZE)),
        )
    raise ValueError(f"Unsupported classifier backend: {backend}")
