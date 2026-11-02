from check_dataset import check, label_for, parse_label_file
from compliance import FailAlerter


# --- FailAlerter: NO-JACKET alert after alert_after_seconds of continuous FAIL ---

def test_alert_fires_once_after_threshold():
    a = FailAlerter(alert_after=10)
    assert a.update(1, ok=False, now=0) is None
    assert a.update(1, ok=False, now=9.9) is None
    assert a.update(1, ok=False, now=10) == 10
    assert a.is_alerting(1)
    assert a.update(1, ok=False, now=30) is None   # no repeat alerts for the same streak


def test_pass_resets_the_timer():
    a = FailAlerter(alert_after=10)
    a.update(1, ok=False, now=0)
    a.update(1, ok=True, now=8)                    # puts the jacket on
    assert a.update(1, ok=False, now=12) is None   # new streak starts at 12
    assert a.update(1, ok=False, now=22) == 10


def test_new_streak_after_pass_can_alert_again():
    a = FailAlerter(alert_after=5)
    a.update(1, ok=False, now=0)
    assert a.update(1, ok=False, now=5) == 5
    a.update(1, ok=True, now=6)
    assert not a.is_alerting(1)
    a.update(1, ok=False, now=7)
    assert a.update(1, ok=False, now=12) == 5


def test_untracked_people_never_alert():
    a = FailAlerter(alert_after=0)
    assert a.update(None, ok=False, now=100) is None


def test_prune_forgets_people_who_left():
    a = FailAlerter(alert_after=10)
    a.update(1, ok=False, now=0)
    a.prune(active_ids=set())
    assert a.update(1, ok=False, now=9) is None    # timer restarted, not carried over


# --- check_dataset: label validation ---

def test_label_parsing_counts_good_boxes_and_reports_bad_lines(tmp_path):
    label = tmp_path / "a.txt"
    label.write_text(
        "0 0.5 0.5 0.2 0.3\n"          # good
        "1 0.5 0.5 0.1 0.1\n"          # class 1 doesn't exist in a 1-class dataset
        "0 1.5 0.5 0.1 0.1\n"          # not normalised
        "0 0.1 0.1 0.2 0.1 0.3 0.3\n"  # polygon
    )
    boxes, problems = parse_label_file(label, num_classes=1)
    assert boxes == 1
    assert len(problems) == 3


def test_label_path_follows_yolo_convention(tmp_path):
    assert label_for(tmp_path / "train" / "images" / "x.jpg") == tmp_path / "train" / "labels" / "x.txt"


def _make_dataset(root, class_names):
    for split in ("train", "valid", "test"):
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)
        (root / split / "images" / "jacket.jpg").write_bytes(b"")
        (root / split / "labels" / "jacket.txt").write_text("0 0.5 0.5 0.2 0.3\n")
        (root / split / "images" / "empty.jpg").write_bytes(b"")
        (root / split / "labels" / "empty.txt").write_text("")
    data = root / "data.yaml"
    names = "\n".join(f"  - {n}" for n in class_names)
    data.write_text(f"train: ../train/images\nval: ../valid/images\ntest: ../test/images\nnames:\n{names}\n")
    return data


CFG = {"classes": [{"name": "KOE_Green_Jacket"}],
       "targets": {"positive_images": 1, "hard_negative_images": 1, "other_negative_images": 0}}


def test_check_passes_on_a_correct_roboflow_export(tmp_path):
    assert check(_make_dataset(tmp_path, ["KOE_Green_Jacket"]), CFG)


def test_check_fails_on_misspelled_class(tmp_path):
    assert not check(_make_dataset(tmp_path, ["koe_green_jacket"]), CFG)
