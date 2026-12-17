from pathlib import Path

from vehicle_detection.classifier.species_classifier import TemporalVotingAggregator
from vehicle_detection.taxonomy import Taxonomy

TAXONOMY_PATH = Path(__file__).resolve().parents[1] / "configs" / "taxonomy.yaml"


def test_temporal_voting_locks_after_min_votes_and_restricts_coarse():
    tax = Taxonomy.from_yaml(TAXONOMY_PATH)
    agg = TemporalVotingAggregator(
        taxonomy=tax,
        ema_alpha=0.5,
        min_votes=2,
        confidence_threshold=0.6,
        restrict_to_coarse=True,
        interval_frames=5,
    )

    # Frame 0: should classify
    assert agg.should_classify(track_id=7, frame_idx=0)
    # Feed noisy out-of-coarse class 'sedan' alongside in-coarse 'mbt_tank'
    d1 = agg.update(
        track_id=7,
        coarse_name="armored_vehicle",
        probs={"sedan": 0.7, "mbt_tank": 0.25, "ifv_apc_tracked": 0.05},
        frame_idx=0,
    )
    # Only 1 vote so far -> not locked yet (fallback to coarse display)
    assert not d1.is_locked
    assert d1.fine_species is None
    assert "identifying" in d1.display_label

    # Interval gating prevents redundant classification on frame 2
    assert not agg.should_classify(track_id=7, frame_idx=2)
    assert agg.should_classify(track_id=7, frame_idx=5)

    # Frame 5: second vote locks 'mbt_tank' (and ignores 'sedan' due to coarse restriction)
    d2 = agg.update(
        track_id=7,
        coarse_name="armored_vehicle",
        probs={"mbt_tank": 0.9, "ifv_apc_tracked": 0.1},
        frame_idx=5,
    )
    assert d2.is_locked
    assert d2.fine_species == "mbt_tank"
    assert d2.confidence >= 0.8


def test_temporal_voting_keeps_coarse_consistent_with_locked_species():
    tax = Taxonomy.from_yaml(TAXONOMY_PATH)
    agg = TemporalVotingAggregator(
        taxonomy=tax,
        ema_alpha=0.5,
        min_votes=2,
        confidence_threshold=0.6,
        restrict_to_coarse=True,
        interval_frames=5,
    )

    agg.update(
        track_id=12,
        coarse_name="civilian_heavy",
        probs={"truck_cargo": 0.9, "bus": 0.1},
        frame_idx=0,
    )
    d_lock = agg.update(
        track_id=12,
        coarse_name="civilian_heavy",
        probs={"truck_cargo": 0.9, "bus": 0.1},
        frame_idx=5,
    )
    assert d_lock.is_locked
    assert d_lock.fine_species == "truck_cargo"
    assert d_lock.coarse_name == "civilian_heavy"

    # Detector flickers coarse class to 'civilian_light' on a later frame:
    # locked species decision must remain consistent with its parent coarse class.
    d_flicker = agg.get_decision(track_id=12, coarse_name="civilian_light")
    assert d_flicker.is_locked
    assert d_flicker.fine_species == "truck_cargo"
    assert d_flicker.coarse_name == "civilian_heavy"
