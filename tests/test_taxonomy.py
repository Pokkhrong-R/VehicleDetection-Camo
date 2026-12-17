from pathlib import Path

from vehicle_detection.data.map_datasets import (
    convert_dota_label_file,
    parse_vedai_line,
    remap_roboflow_yolo_obb,
)
from vehicle_detection.taxonomy import Taxonomy

TAXONOMY_PATH = Path(__file__).resolve().parents[1] / "configs" / "taxonomy.yaml"


def test_taxonomy_loads_6_coarse_and_16_fine():
    tax = Taxonomy.from_yaml(TAXONOMY_PATH)
    assert tax.num_coarse == 6
    assert tax.num_fine == 16
    assert tax.coarse_name(0) == "civilian_light"
    assert tax.coarse_name(3) == "armored_vehicle"
    assert tax.coarse_name(5) == "heavy_construction"
    assert "mbt_tank" in tax.fine_species_for_coarse("armored_vehicle")
    assert "apc_wheeled" in tax.fine_species_for_coarse("armored_vehicle")
    assert "heavy_construction" in tax.fine_species_for_coarse("heavy_construction")


def test_dataset_label_mapping():
    tax = Taxonomy.from_yaml(TAXONOMY_PATH)
    assert tax.map_dataset_label("fair1m", "Cargo Truck") == (
        1,
        "civilian_heavy",
        "truck_cargo",
    )
    assert tax.map_dataset_label("fair1m", "Truck Tractor") == (
        1,
        "civilian_heavy",
        "truck_cargo",
    )
    assert tax.map_dataset_label("fair1m", "Excavator") == (
        5,
        "heavy_construction",
        "heavy_construction",
    )
    assert tax.map_dataset_label("mvrsd", "MCV") == (
        5,
        "heavy_construction",
        "heavy_construction",
    )
    assert tax.map_dataset_label("mvrsd", "AFV") == (
        3,
        "armored_vehicle",
        None,
    )
    assert tax.map_dataset_label("military_generic", "MBT") == (
        3,
        "armored_vehicle",
        "mbt_tank",
    )
    assert tax.map_dataset_label("mv_detection_fecl", "Civilian car") == (
        0,
        "civilian_light",
        None,
    )
    assert tax.map_dataset_label("mv_detection_fecl", "Engineeer-vehicle") == (
        5,
        "heavy_construction",
        "heavy_construction",
    )
    assert tax.map_dataset_label("mv_detection_fecl", "Technical") == (
        2,
        "military_utility",
        None,
    )
    assert tax.map_dataset_label("mv_detection_fecl", "Signal-EWar") == (
        2,
        "military_utility",
        None,
    )
    assert tax.map_dataset_label("mv_detection_fecl", "AAA") == (
        4,
        "artillery_missile",
        None,
    )
    assert tax.map_dataset_label("mil_det", "heavy vehicle") == (
        3,
        "armored_vehicle",
        None,
    )
    assert tax.map_dataset_label("dota", "plane") is None


def test_convert_dota_label_file(tmp_path: Path):
    tax = Taxonomy.from_yaml(TAXONOMY_PATH)
    lbl = tmp_path / "sample.txt"
    lbl.write_text(
        "100 100 200 100 200 150 100 150 Cargo Truck 0\n"
        "50 50 80 50 80 70 50 70 plane 0\n",
        encoding="utf-8",
    )
    lines, kept, skipped = convert_dota_label_file(
        label_path=lbl,
        image_size=(1000, 500),
        dataset_name="fair1m",
        taxonomy=tax,
    )
    assert kept == 1
    assert skipped == 1
    assert len(lines) == 1
    parts = lines[0].split()
    assert parts[0] == "1"  # civilian_heavy
    assert len(parts) == 9


def test_parse_vedai_line():
    # cx cy orient cls_id(11=pickup) contained occluded x1 x2 x3 x4 y1 y2 y3 y4
    line = "120.5 240.0 0.5 11 0 0 110 130 130 110 230 230 250 250"
    parsed = parse_vedai_line(line)
    assert parsed is not None
    coords, label = parsed
    assert label == "pickup"
    assert coords == [110.0, 230.0, 130.0, 230.0, 130.0, 250.0, 110.0, 250.0]


def test_remap_roboflow_obb_rejects_hbb(tmp_path: Path):
    tax = Taxonomy.from_yaml(TAXONOMY_PATH)
    rf_yaml = tmp_path / "data.yaml"
    rf_yaml.write_text("names: ['tank', 'person']\n", encoding="utf-8")

    lbl_in = tmp_path / "in_labels"
    lbl_out = tmp_path / "out_labels"
    lbl_in.mkdir()
    (lbl_in / "img1.txt").write_text(
        "0 0.1 0.1 0.2 0.1 0.2 0.2 0.1 0.2\n"  # Valid OBB tank -> coarse 4
        "0 0.5 0.5 0.2 0.2\n"                  # HBB line -> must be rejected
        "1 0.3 0.3 0.4 0.3 0.4 0.4 0.3 0.4\n", # person -> skipped
        encoding="utf-8",
    )

    stats = remap_roboflow_yolo_obb(
        roboflow_data_yaml=rf_yaml,
        labels_dir=lbl_in,
        output_labels_dir=lbl_out,
        taxonomy=tax,
    )
    assert stats.objects_kept == 1
    assert stats.hbb_rejected == 1
    assert stats.objects_skipped == 1
    assert stats.per_coarse_counts == {"armored_vehicle": 1}
    out_lines = (lbl_out / "img1.txt").read_text(encoding="utf-8").strip().splitlines()
    assert len(out_lines) == 1
    assert out_lines[0].startswith("3 ")
