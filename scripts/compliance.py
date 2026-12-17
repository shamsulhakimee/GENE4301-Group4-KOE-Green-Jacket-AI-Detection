"""
Jacket / no-jacket logic for the KOE green jacket detector.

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
    Assign each jacket box to the person containing the largest share of it.

    Returns one entry per jacket box: the index of its person, or None when it
    fits no person box. One person can own several boxes (an open jacket is
    often detected in pieces), but a box never counts for two people. Ties go
    to the smaller, tighter person box.
    """
    owners = []
    for jacket in jacket_boxes:
        best, best_key = None, None
        for i, person in enumerate(person_boxes):
            ratio = overlap_ratio(jacket, person)
            if ratio < min_overlap:
                continue
            key = (ratio, -box_area(person))
            if best_key is None or key > best_key:
                best, best_key = i, key
        owners.append(best)
    return owners


def merge_jackets(jacket_boxes, scores, owners):
    """
    One (box, score) per jacket to draw: pieces owned by the same person are
    joined into one box with the best score. Unowned jackets stay separate.
    """
    merged = {}
    for j, (box, score, owner) in enumerate(zip(jacket_boxes, scores, owners)):
        key = ("person", owner) if owner is not None else ("jacket", j)
        if key in merged:
            old, old_score = merged[key]
            box = (min(old[0], box[0]), min(old[1], box[1]), max(old[2], box[2]), max(old[3], box[3]))
            score = max(old_score, score)
        merged[key] = (tuple(box), score)
    return list(merged.values())


def count_people(wearing, owners):
    """
    Frame totals, counted as in the training notebook. A jacket with no person
    box counts as a wearer, because the person detector misses people in crowds.
    """
    with_jacket = sum(wearing)
    return {
        "people": len(wearing),
        "with_jacket": with_jacket + owners.count(None),
        "without_jacket": len(wearing) - with_jacket,
    }


class DecisionSmoother:
    """Majority vote over the last `window` frames per tracked person, so labels don't flicker."""

    def __init__(self, window=15):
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
