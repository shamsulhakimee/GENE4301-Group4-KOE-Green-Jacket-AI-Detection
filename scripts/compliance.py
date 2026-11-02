"""
PASS/FAIL logic for the KOE Green Jacket detector.

A person counts as wearing the jacket when a detected jacket box lies mostly
inside that person's box. Boxes are (x1, y1, x2, y2) in pixels.
"""

from collections import deque


def box_area(box):
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def overlap_ratio(inner, outer):
    """Fraction of the `inner` box's area that lies inside the `outer` box."""
    area = box_area(inner)
    if area == 0:
        return 0.0
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    return box_area((ix1, iy1, ix2, iy2)) / area


def match_jackets(person_boxes, jacket_boxes, min_overlap=0.5):
    """
    Return one bool per person: True if a jacket is assigned to that person.

    Each jacket goes to at most one person — the one containing the largest
    share of it (ties go to the smaller, tighter person box). This stops one
    jacket from marking two overlapping people as PASS.
    """
    wearing = [False] * len(person_boxes)
    for jacket in jacket_boxes:
        best, best_key = None, None
        for i, person in enumerate(person_boxes):
            ratio = overlap_ratio(jacket, person)
            if ratio < min_overlap:
                continue
            key = (ratio, -box_area(person))
            if best_key is None or key > best_key:
                best, best_key = i, key
        if best is not None:
            wearing[best] = True
    return wearing


class DecisionSmoother:
    """Majority vote over the last `window` frames per tracked person, so labels don't flicker."""

    def __init__(self, window=10):
        self.window = window
        self.history = {}

    def update(self, track_id, wearing):
        if track_id is None:
            return wearing
        votes = self.history.setdefault(track_id, deque(maxlen=self.window))
        votes.append(wearing)
        return sum(votes) * 2 >= len(votes)

    def prune(self, active_ids):
        """Forget people who have left the frame."""
        for track_id in list(self.history):
            if track_id not in active_ids:
                del self.history[track_id]


class FailAlerter:
    """
    Raise a NO-JACKET alert once per person after they've shown FAIL continuously
    for `alert_after` seconds (configs/detector.yaml: alert_after_seconds).

    A PASS resets that person's timer. Untracked people (no ID) never alert,
    because there's no way to know it's the same person across frames.
    """

    def __init__(self, alert_after=10.0):
        self.alert_after = alert_after
        self.fail_since = {}   # track_id -> time FAIL started
        self.alerted = set()   # track_ids already alerted during this FAIL streak

    def update(self, track_id, ok, now):
        """Return the seconds spent in FAIL if this call raises a new alert, else None."""
        if track_id is None:
            return None
        if ok:
            self.fail_since.pop(track_id, None)
            self.alerted.discard(track_id)
            return None
        start = self.fail_since.setdefault(track_id, now)
        if track_id not in self.alerted and now - start >= self.alert_after:
            self.alerted.add(track_id)
            return now - start
        return None

    def is_alerting(self, track_id):
        return track_id in self.alerted

    def prune(self, active_ids):
        """Forget people who have left the frame."""
        for track_id in list(self.fail_since):
            if track_id not in active_ids:
                del self.fail_since[track_id]
                self.alerted.discard(track_id)
