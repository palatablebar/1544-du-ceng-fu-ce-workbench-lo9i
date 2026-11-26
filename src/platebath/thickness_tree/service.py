from hashlib import sha256
from math import fsum, isfinite, sqrt
from statistics import median

from ..bath_lots.contracts import WindowRule
from .contracts import MODEL_NAME, Fit, Prediction
from .baseline import baseline_review
from .diagnostics import explain_thickness_tree
from .tree_model import fit_kernel, score_kernel
from .approval import (
    APPROVED,
    CANDIDATE,
    CANDIDATE_UNAVAILABLE,
    MAE_NOT_LOWER,
    MAE_TIE,
    MORE_MISSES,
    NO_OVER_LINE,
    NO_REPLAY,
    ORIGINAL,
    ZoneTreeDecision,
    approve_zone_trees,
    blend_predictions,
    decide_zone,
    decision_map,
    paired_replay,
    whole_shift_mae,
    zone_tree_map,
)


def train_series(history):
    timetable = {}
    for item in history:
        if item.key in timetable:
            raise ValueError('出现相同单号的两个拟合目标')
        if item.outcome is None or not isfinite(item.outcome) or not all(map(isfinite,item.values)):
            raise ValueError('连续量测和实绩必须有限')
        timetable[item.key] = item
    return tuple(sorted(timetable.values(),key=lambda row:(row.day,row.key)))


def fit_model(history, feature_stamp):
    ordered = train_series(history)
    if len(ordered)<8 or not feature_stamp:
        raise ValueError('拟合时段失效或有效连续量测少于八条')
    fitted, details = fit_kernel(ordered)
    actuals = tuple(item.outcome for item in ordered)
    centre = median(actuals)
    spread = sqrt(fsum((value-centre)**2 for value in actuals)/len(actuals))
    signature = tuple((item.day,item.key,item.cohort,item.values,item.outcome,item.observed) for item in ordered)
    digest = sha256(repr((feature_stamp,MODEL_NAME,signature)).encode()).hexdigest()[:16]
    return Fit(MODEL_NAME,feature_stamp,digest,fitted,(*details,('实绩中位',centre),('实绩中位根偏差',spread)))


def _ordered_history(history):
    return tuple(sorted(history, key=lambda row: (row.day, row.key)))


def _span_bounds(train_span):
    span = train_span or WindowRule.standard().train
    if isinstance(span, (tuple, list)):
        return int(span[0]), int(span[1])
    return span.begin, span.end


def late_window_rows(history, train_span=None):
    """Return tickets in the chronological second half of the fit window."""
    ordered = _ordered_history(history)
    begin, end = _span_bounds(train_span)
    middle = begin + (end - begin) // 2
    return tuple(row for row in ordered if middle <= row.day < end)


def chronological_half(history):
    ordered = train_series(history)
    return ordered[len(ordered) // 2:]


def fit_candidate_model(history, feature_stamp, train_span=None):
    ordered = _ordered_history(history)
    if train_span is None:
        # Unit callers provide the ordered fit series rather than a calendar.
        late = ordered[len(ordered) // 2:]
    else:
        late = late_window_rows(ordered, train_span)
        if len(late) < 8:
            # Uneven mature labels can leave the fixed half under-populated.
            late = ordered[len(ordered) // 2:]
    candidate_fit = fit_model(late, feature_stamp)
    return candidate_fit


train_candidate_model = fit_candidate_model
train_candidate = fit_candidate_model


def predict_one(fit, sample):
    predicted, coefficients = score_kernel(fit.parameters,sample)
    inspected = (predicted,*coefficients)
    if not all(isfinite(number) for number in inspected):
        raise ValueError('连续值计算溢出')
    if predicted<0:
        raise ArithmeticError('连续计算结果低于物理下限')
    data = sample.excursions, sample.outcome, sample.observed, sample.input_values
    return Prediction(sample.key,sample.cohort,sample.day,predicted,tuple(coefficients),sample.missing,*data)


def predict(fit, observations, feature_stamp):
    if fit.feature == feature_stamp:
        return tuple(predict_one(fit,point) for point in observations)
    raise ValueError('连续模型与拟合量测版本不相容')


def compare_batches(fit, groups, feature_stamp):
    separate = tuple(prediction for group in groups for prediction in predict(fit, group, feature_stamp))
    return separate == predict(fit, (row for group in groups for row in group), feature_stamp)


# Descriptive aliases used by the zone-tree approval/workbench layer.
select_zone_tree = decide_zone
choose_zone_tree = decide_zone
select_tree = decide_zone
decide_tree = decide_zone
choose_tree = decide_zone
compare_zone_trees = approve_zone_trees
compare_trees = approve_zone_trees
select_zone_trees = approve_zone_trees
choose_trees = approve_zone_trees
select_tree_map = zone_tree_map
choose_tree_map = zone_tree_map

def inspection_rows(fit, sections):
    """Return model-specific evidence for the current run without retraining."""
    return (explain_thickness_tree(fit, sections.calibration, sections.replay, sections.live)
            + baseline_review(fit, sections.train, sections.replay))
