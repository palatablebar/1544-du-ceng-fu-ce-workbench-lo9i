from .approval import (
    CANDIDATE,
    ORIGINAL,
    ZoneTreeDecision,
    approve_zone_trees,
    decide_zone,
    decision_map,
    whole_shift_mae,
)

select_tree = decide_zone
select_zone_tree = decide_zone
select_trees = approve_zone_trees

__all__ = (
    'CANDIDATE',
    'ORIGINAL',
    'ZoneTreeDecision',
    'approve_zone_trees',
    'decide_zone',
    'decision_map',
    'whole_shift_mae',
    'select_tree',
    'select_zone_tree',
    'select_trees',
)
