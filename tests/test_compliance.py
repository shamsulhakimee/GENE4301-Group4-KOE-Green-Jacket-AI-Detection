from compliance import DecisionSmoother, count_people, match_jackets, merge_jackets, overlap_ratio


def test_overlap_ratio_fully_inside():
    assert overlap_ratio((10, 10, 20, 20), (0, 0, 100, 100)) == 1.0


def test_overlap_ratio_half_inside():
    assert overlap_ratio((0, 0, 20, 10), (10, 0, 100, 100)) == 0.5


def test_overlap_ratio_no_overlap_or_empty_box():
    assert overlap_ratio((0, 0, 10, 10), (50, 50, 60, 60)) == 0.0
    assert overlap_ratio((5, 5, 5, 5), (0, 0, 10, 10)) == 0.0


def test_only_the_person_with_the_jacket_is_marked():
    people = [(0, 0, 100, 300), (200, 0, 300, 300)]
    jackets = [(10, 60, 90, 180)]
    assert match_jackets(people, jackets) == [0]


def test_no_people_or_no_jackets():
    assert match_jackets([], [(0, 0, 10, 10)]) == [None]
    assert match_jackets([(0, 0, 100, 300)], []) == []


def test_jacket_mostly_outside_person_does_not_count():
    people = [(0, 0, 100, 300)]
    jackets = [(80, 60, 200, 180)]  # only ~17% inside
    assert match_jackets(people, jackets) == [None]


def test_one_jacket_marks_only_one_of_two_overlapping_people():
    # Two people overlap; the jacket sits fully inside both boxes.
    people = [(0, 0, 200, 300), (50, 0, 150, 300)]
    jackets = [(60, 60, 140, 180)]
    # Tie on overlap -> goes to the tighter (smaller) box.
    assert match_jackets(people, jackets) == [1]


def test_several_jacket_pieces_on_one_person_count_and_draw_once():
    jackets = [(5, 60, 45, 180), (55, 70, 95, 190)]
    owners = match_jackets([(0, 0, 100, 300)], jackets)
    assert owners == [0, 0]
    assert merge_jackets(jackets, [0.5, 0.8], owners) == [((5, 60, 95, 190), 0.8)]
    assert count_people([True], owners) == {"people": 1, "with_jacket": 1, "without_jacket": 0}


def test_jackets_without_a_person_box_are_drawn_separately_and_counted():
    jackets = [(0, 0, 10, 10), (50, 50, 60, 60)]
    assert merge_jackets(jackets, [0.5, 0.6], [None, None]) == [(jackets[0], 0.5), (jackets[1], 0.6)]
    counts = count_people([True, False, False], [0, None])
    assert counts == {"people": 3, "with_jacket": 2, "without_jacket": 2}


def test_smoother_majority_vote_and_untracked_passthrough():
    s = DecisionSmoother(window=3)
    assert s.update(1, True) is True
    assert s.update(1, False) is True   # 1 of 2 -> tie counts as wearing
    assert s.update(1, False) is False  # 1 of 3
    assert s.update(None, True) is True


def test_smoother_prune_forgets_departed_people():
    s = DecisionSmoother(window=5)
    s.update(1, False)
    s.update(2, True)
    s.prune({2})
    assert 1 not in s.history and 2 in s.history
