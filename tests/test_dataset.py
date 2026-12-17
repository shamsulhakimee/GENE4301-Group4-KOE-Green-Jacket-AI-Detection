import pytest

from check_dataset import check, label_for, read_labels


def test_boxes_and_polygons_are_read_and_bad_lines_reported(tmp_path):
    label = tmp_path / "a.txt"
    label.write_text(
        "0 0.5 0.5 0.2 0.4\n"          # box
        "0 0.1 0.2 0.3 0.2 0.2 0.6\n"  # polygon
        "1 0.5 0.5 0.1 0.1\n"          # class 1 doesn't exist
        "0 1.5 0.5 0.1 0.1\n"          # outside 0-1
        "0 0.5 0.5 0.1\n"              # incomplete
    )
    boxes, problems = read_labels(label)
    assert boxes[0] == pytest.approx((0.4, 0.3, 0.6, 0.7))
    assert boxes[1] == (0.1, 0.2, 0.3, 0.6)
    assert len(boxes) == 2 and len(problems) == 3


def test_missing_label_file_means_no_jackets(tmp_path):
    assert read_labels(tmp_path / "none.txt") == ([], [])


def test_label_path_follows_yolo_convention(tmp_path):
    assert label_for(tmp_path / "train" / "images" / "x.jpg") == tmp_path / "train" / "labels" / "x.txt"


def make_dataset(root, name):
    for split in ("train", "valid", "test"):
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)
        (root / split / "images" / "jacket.jpg").write_bytes(b"")
        (root / split / "labels" / "jacket.txt").write_text("0 0.5 0.5 0.2 0.3\n")
        (root / split / "images" / "empty.jpg").write_bytes(b"")
    data = root / "data.yaml"
    data.write_text(f"train: train/images\nval: ../valid/images\ntest: test/images\nnames: ['{name}']\n")
    return data


def test_check_accepts_a_good_dataset_and_rejects_a_wrong_class(tmp_path):
    assert check(make_dataset(tmp_path / "good", "green_jacket"))
    assert not check(make_dataset(tmp_path / "bad", "jacket"))
