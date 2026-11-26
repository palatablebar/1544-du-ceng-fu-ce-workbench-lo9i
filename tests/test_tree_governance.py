from types import SimpleNamespace

import pytest

from platebath.pipeline import execute, open_fixture, preview
from platebath.thickness_tree.approval import (
    CANDIDATE,
    ORIGINAL,
    approve_zone_trees,
    decide_zone,
)
from platebath.thickness_tree.service import late_window_rows


def prediction(key, zone, score, outcome, observed=True):
    return SimpleNamespace(key=key, cohort=zone, score=score, outcome=outcome, observed=observed)


def test_replay_comparison_must_pair_same_tickets():
    baseline = [prediction('a', 'z', 1, 1), prediction('b', 'z', 2, 2)]
    candidate = [prediction('a', 'z', 1, 1)]
    with pytest.raises(ValueError, match='同一批'):
        approve_zone_trees(baseline, candidate)


def test_lower_zone_mae_with_safe_misses_approves_candidate():
    baseline = [prediction('a', 'z', 2.0, 3.0), prediction('b', 'z', 1.0, 1.0)]
    candidate = [prediction('a', 'z', 2.5, 3.0), prediction('b', 'z', 1.0, 1.0)]
    decision = decide_zone('z', baseline, candidate)
    assert decision.selected == CANDIDATE
    assert decision.reason_code == 'CANDIDATE_APPROVED'


def test_extra_overline_miss_keeps_original_even_when_mae_is_lower():
    baseline = [
        prediction('a', 'z', 2.4, 3.0),
        prediction('b', 'z', 3.1, 3.0),
        prediction('c', 'z', 1.0, 1.0),
    ]
    candidate = [
        prediction('a', 'z', 2.4, 3.0),
        prediction('b', 'z', 2.0, 3.0),
        prediction('c', 'z', 1.0, 1.0),
    ]
    # Make candidate numerically closer overall while adding the threshold miss.
    candidate[1].score = 2.29
    candidate[2].score = 1.9
    decision = decide_zone('z', baseline, candidate)
    assert decision.selected == ORIGINAL
    assert decision.candidate_misses > decision.baseline_misses
    assert '漏判' in decision.reason


@pytest.mark.parametrize('candidate_scores,code', [
    ([4.0], 'MAE_TIE_USE_ORIGINAL'),
    ([0.0], 'NO_OVERLINE_ACTUAL_USE_ORIGINAL'),
])
def test_tie_and_no_overline_use_original(candidate_scores, code):
    if code == 'MAE_TIE_USE_ORIGINAL':
        baseline = [prediction('a', 'z', 2.0, 3.0)]
        candidate = [prediction('a', 'z', candidate_scores[0], 3.0)]
    else:
        baseline = [prediction('a', 'z', 2.0, 1.0)]
        candidate = [prediction('a', 'z', candidate_scores[0], 1.0)]
    decision = decide_zone('z', baseline, candidate)
    assert decision.selected == ORIGINAL
    assert decision.reason_code == code


def test_late_window_is_second_half_and_half_open():
    rows = [SimpleNamespace(day=day, key=f'k{day}', outcome=1.0, observed=True,
                            values=(0.0, 0.0, 0.0, 0.0, 0.0))
            for day in range(0, 40)]
    late = late_window_rows(rows, SimpleNamespace(begin=0, end=40))
    assert [row.day for row in late] == list(range(20, 40))


def test_workbench_reports_tree_and_reason_for_every_live_zone():
    report = preview()
    live_zones = {row['zone'] for row in report['rows']}
    assert live_zones <= set(report['zone_trees'])
    stage = report['sections'][3]
    assert stage['tree_audit_title'] == '每区用树和原因'
    for zone in live_zones:
        choice = report['zone_trees'][zone]
        assert choice['tree'] in {'原树', '候选树'}
        assert choice['reason']
        assert choice['reason_code']
        assert zone in stage['zone_trees']
    for row in report['rows']:
        assert row['tree_name'] in {'原树', '候选树'}
        assert row['tree_reason']


def test_tree_choice_survives_record_reorder_and_live_labels():
    dataset = open_fixture()
    forward = execute(dataset['records'])
    backward = execute(list(reversed(dataset['records'])))
    assert forward['tree_decisions'] == backward['tree_decisions']
    assert forward['zone_trees'] == backward['zone_trees']

    labelled = [dict(row) for row in dataset['records']]
    live = next(row for row in labelled if 88 <= row['day'] < 3650)
    live.update(result_day=94, outcome=9.9)
    changed = execute(labelled)
    assert changed['tree_decisions'] == forward['tree_decisions']
    assert [row['estimate'] for row in changed['rows']] == [
        row['estimate'] for row in forward['rows']
    ]
