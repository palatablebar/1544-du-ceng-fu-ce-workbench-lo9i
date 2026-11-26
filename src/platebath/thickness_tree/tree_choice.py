from .approval import *  # noqa: F401,F403
from .approval import (
    CANDIDATE,
    ORIGINAL,
    ZoneTreeDecision,
    approve_zone_trees,
    decide_zone,
    decision_map,
    whole_shift_mae,
)

choose_zone_tree = decide_zone
select_zone_tree = decide_zone
choose_tree = decide_zone
select_tree = decide_zone
choose_zone_trees = approve_zone_trees
select_zone_trees = approve_zone_trees
choose_trees = approve_zone_trees
select_trees = approve_zone_trees
compare_trees = approve_zone_trees

__all__ = (
    'CANDIDATE', 'ORIGINAL', 'ZoneTreeDecision', 'approve_zone_trees',
    'decide_zone', 'decision_map', 'whole_shift_mae', 'choose_zone_tree',
    'select_zone_tree', 'choose_tree', 'select_tree', 'choose_zone_trees',
    'select_zone_trees', 'choose_trees', 'select_trees', 'compare_trees',
)
