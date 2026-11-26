from dataclasses import dataclass
from math import fsum, isfinite
from typing import Iterable

OVER_LINE = 2.3
ORIGINAL = 'original'
BASELINE = ORIGINAL
OLD_TREE = ORIGINAL
CANDIDATE = 'candidate'
NEW_TREE = CANDIDATE

APPROVED = 'CANDIDATE_APPROVED'
MAE_TIE = 'MAE_TIE_USE_ORIGINAL'
MAE_NOT_LOWER = 'MAE_NOT_LOWER_USE_ORIGINAL'
MORE_MISSES = 'MORE_OVERLINE_MISSES_USE_ORIGINAL'
NO_OVER_LINE = 'NO_OVERLINE_ACTUAL_USE_ORIGINAL'
NO_REPLAY = 'NO_MATURE_REPLAY_USE_ORIGINAL'
CANDIDATE_UNAVAILABLE = 'CANDIDATE_UNAVAILABLE_USE_ORIGINAL'

REASON_TEXT = {
    APPROVED: '候选树分区平均绝对误差更低，且未增加超线漏判，获准在本区使用',
    MAE_TIE: '分区误差打平，按保守规则继续用原树',
    MAE_NOT_LOWER: '候选树分区平均绝对误差未低于原树，继续用原树',
    MORE_MISSES: '换树会多漏判超线挂具，该分区继续用原树',
    NO_OVER_LINE: '分区无超线实绩，无法验证漏判风险，按规则继续用原树',
    NO_REPLAY: '本区没有两棵树共用的成熟回放单，继续用原树',
    CANDIDATE_UNAVAILABLE: '后半段候选树不能完成拟合或比较，继续用原树',
}


@dataclass(frozen=True, slots=True)
class ZoneTreeDecision:
    cohort: str
    selected: str
    reason_code: str
    replay_count: int
    over_line_actuals: int
    baseline_mae: float | None
    candidate_mae: float | None
    baseline_misses: int
    candidate_misses: int
    baseline_fingerprint: str = ''
    candidate_fingerprint: str = ''
    reason: str = ''

    def __post_init__(self):
        if self.selected not in (ORIGINAL, CANDIDATE):
            raise ValueError('未知的用树选择')
        if not self.reason:
            object.__setattr__(self, 'reason', REASON_TEXT[self.reason_code])

    @property
    def uses_candidate(self) -> bool:
        return self.selected == CANDIDATE

    # Compatibility aliases for callers describing the same decision.
    @property
    def tree(self) -> str:
        return self.selected

    @property
    def tree_role(self) -> str:
        return 'candidate' if self.uses_candidate else 'baseline'

    @property
    def selected_tree(self) -> str:
        return '候选树' if self.uses_candidate else '原树'

    def __getitem__(self, key):
        if key in ('tree_role', 'selected_tree', 'uses_candidate'):
            return getattr(self, key)
        return getattr(self, key)

    def get(self, key, default=None):
        return getattr(self, key, default)

    def keys(self):
        return tuple(self.__dataclass_fields__) + ('tree_role', 'selected_tree', 'uses_candidate')

    def evidence(self) -> dict:
        baseline_mae = None if self.baseline_mae is None else round(self.baseline_mae, 6)
        candidate_mae = None if self.candidate_mae is None else round(self.candidate_mae, 6)
        improvement = None
        if self.baseline_mae is not None and self.candidate_mae is not None:
            improvement = round(self.baseline_mae - self.candidate_mae, 6)
        return {
            'zone': self.cohort,
            'cohort': self.cohort,
            '分区': self.cohort,
            '作业区': self.cohort,
            '用树': '候选树（拟合窗后半段）' if self.uses_candidate else '原树（全拟合窗）',
            '选中树': self.selected_tree,
            '树角色': self.tree_role,
            '选择': self.selected,
            '原因码': self.reason_code,
            '原因': self.reason,
            '成熟回放单': self.replay_count,
            '超线实绩': self.over_line_actuals,
            '原树MAE': baseline_mae,
            '候选树MAE': candidate_mae,
            'MAE改善(原树-候选)': improvement,
            '原树漏判': self.baseline_misses,
            '候选树漏判': self.candidate_misses,
            '原树指纹': self.baseline_fingerprint,
            '候选树指纹': self.candidate_fingerprint,
        }


def _mature(points: Iterable) -> list:
    rows = []
    for point in points:
        outcome = point.outcome
        if outcome is None or not getattr(point, 'observed', True):
            continue
        score = point.score
        if not isfinite(score) or not isfinite(outcome):
            raise ValueError('选树比较要求有限估计和实绩')
        rows.append(point)
    return rows


def paired_replay(baseline_predictions, candidate_predictions):
    """Pair two prediction sets by ticket key, independent of input order."""
    baseline = {point.key: point for point in baseline_predictions}
    candidate = {point.key: point for point in candidate_predictions}
    if set(baseline) != set(candidate):
        missing_candidate = tuple(sorted(set(baseline) - set(candidate)))
        missing_baseline = tuple(sorted(set(candidate) - set(baseline)))
        raise ValueError(
            f'两棵树必须用同一批回放单比较: 候选缺 {missing_candidate}, 原树缺 {missing_baseline}'
        )
    pairs = []
    for key in sorted(baseline):
        left, right = baseline[key], candidate[key]
        if left.cohort != right.cohort:
            raise ValueError('同一回放单的作业区在两棵树比较中不一致')
        pairs.append((left, right))
    return tuple(pairs)


def zone_statistics(pairs, threshold: float = OVER_LINE):
    mature = [(left, right) for left, right in pairs if _mature((left,))]
    count = len(mature)
    if count == 0:
        return {'count': 0, 'over_line': 0, 'baseline_mae': None, 'candidate_mae': None,
                'baseline_misses': 0, 'candidate_misses': 0}
    baseline_errors = []
    candidate_errors = []
    baseline_misses = candidate_misses = over_line = 0
    for left, right in mature:
        actual = left.outcome
        baseline_errors.append(abs(left.score - actual))
        candidate_errors.append(abs(right.score - actual))
        is_over_line = actual >= threshold
        over_line += is_over_line
        baseline_misses += bool(is_over_line and left.score < threshold)
        candidate_misses += bool(is_over_line and right.score < threshold)
    return {
        'count': count,
        'over_line': over_line,
        'baseline_mae': fsum(baseline_errors) / count,
        'candidate_mae': fsum(candidate_errors) / count,
        'baseline_misses': baseline_misses,
        'candidate_misses': candidate_misses,
    }


def _same_error(left: float, right: float) -> bool:
    return abs(left - right) <= 1e-12


def decide_zone(cohort, baseline_predictions, candidate_predictions, *,
                threshold: float = OVER_LINE, zones=None,
                baseline_fingerprint: str = '', candidate_fingerprint: str = ''):
    pairs = paired_replay(baseline_predictions, candidate_predictions)
    if zones is not None:
        allowed = frozenset(zones)
        pairs = tuple(pair for pair in pairs if pair[0].cohort in allowed)
    stats = zone_statistics(pairs, threshold)
    common = dict(
        cohort=cohort,
        replay_count=stats['count'],
        over_line_actuals=stats['over_line'],
        baseline_mae=stats['baseline_mae'],
        candidate_mae=stats['candidate_mae'],
        baseline_misses=stats['baseline_misses'],
        candidate_misses=stats['candidate_misses'],
        baseline_fingerprint=baseline_fingerprint,
        candidate_fingerprint=candidate_fingerprint,
    )
    if stats['count'] == 0:
        return ZoneTreeDecision(selected=ORIGINAL, reason_code=NO_REPLAY, **common)
    if stats['over_line'] == 0:
        return ZoneTreeDecision(selected=ORIGINAL, reason_code=NO_OVER_LINE, **common)
    if stats['candidate_misses'] > stats['baseline_misses']:
        return ZoneTreeDecision(selected=ORIGINAL, reason_code=MORE_MISSES, **common)
    if _same_error(stats['candidate_mae'], stats['baseline_mae']):
        return ZoneTreeDecision(selected=ORIGINAL, reason_code=MAE_TIE, **common)
    if stats['candidate_mae'] > stats['baseline_mae']:
        return ZoneTreeDecision(selected=ORIGINAL, reason_code=MAE_NOT_LOWER, **common)
    return ZoneTreeDecision(selected=CANDIDATE, reason_code=APPROVED, **common)


def approve_zone_trees(baseline_predictions, candidate_predictions, *,
                       threshold: float = OVER_LINE, zones=(),
                       baseline_fingerprint: str = '', candidate_fingerprint: str = '',
                       unavailable_reason: str | None = None):
    """Approve a tree independently for every replay/live cohort."""
    pairs = paired_replay(baseline_predictions, candidate_predictions)
    known_zones = {left.cohort for left, _ in pairs}
    requested = tuple(sorted(set(zones) | known_zones))
    decisions = []
    for cohort in requested:
        if unavailable_reason is not None:
            stats = zone_statistics(tuple(pair for pair in pairs if pair[0].cohort == cohort), threshold)
            decisions.append(ZoneTreeDecision(
                cohort=cohort, selected=ORIGINAL, reason_code=CANDIDATE_UNAVAILABLE,
                reason=unavailable_reason, baseline_fingerprint=baseline_fingerprint,
                candidate_fingerprint=candidate_fingerprint,
                replay_count=stats['count'], over_line_actuals=stats['over_line'],
                baseline_mae=stats['baseline_mae'], candidate_mae=stats['candidate_mae'],
                baseline_misses=stats['baseline_misses'],
                candidate_misses=stats['candidate_misses'],
            ))
            continue
        zone_pairs = tuple(pair for pair in pairs if pair[0].cohort == cohort)
        decisions.append(decide_zone(
            cohort, tuple(left for left, _ in zone_pairs),
            tuple(right for _, right in zone_pairs), threshold=threshold,
            baseline_fingerprint=baseline_fingerprint,
            candidate_fingerprint=candidate_fingerprint,
        ))
    return tuple(decisions)


def decision_map(decisions) -> dict:
    return {decision.cohort: decision for decision in decisions}


def zone_tree_map(*args, **kwargs) -> dict:
    return decision_map(approve_zone_trees(*args, **kwargs))


def select_prediction(reference, baseline_by_key, candidate_by_key, choices):
    """Return the approved-tree prediction for one ticket."""
    choice = choices.get(reference.cohort)
    if choice is not None and choice.uses_candidate:
        return candidate_by_key[reference.key]
    return baseline_by_key[reference.key]


def blend_predictions(references, baseline_predictions, candidate_predictions, decisions):
    choices = decision_map(decisions)
    baseline_by_key = {point.key: point for point in baseline_predictions}
    candidate_by_key = {point.key: point for point in candidate_predictions}
    return tuple(select_prediction(point, baseline_by_key, candidate_by_key, choices)
                 for point in references)


def whole_shift_mae(predictions) -> float | None:
    mature = _mature(predictions)
    if not mature:
        return None
    return fsum(abs(point.score - point.outcome) for point in mature) / len(mature)
