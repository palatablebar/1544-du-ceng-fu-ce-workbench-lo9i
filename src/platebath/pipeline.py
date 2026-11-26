from dataclasses import replace
import json
from pathlib import Path

from .hanger_tickets import service as intake_service
from .bath_lots import service as cohort_service
from .deposit_factors import service as feature_service
from .thickness_tree import service as model_service
from .thickness_tree.approval import (
    CANDIDATE,
    ORIGINAL,
    approve_zone_trees,
    decide_zone,
    whole_shift_mae,
)
from .gauge_bands import service as calibration_service
from .solution_mix import service as monitor_service
from .retest_bench import service as dispatch_service
from .coating_disposition import service as audit_service
from .bath_lots import contracts as window_contract

PRESET = Path(__file__).resolve().parents[2] / 'sample_data' / 'hanger_tickets_sample.json'
select_zone_tree = decide_zone
decide_tree = decide_zone
select_zone_trees = approve_zone_trees
choose_tree = decide_zone
choose_trees = approve_zone_trees
compare_trees = approve_zone_trees
tree_decisions = approve_zone_trees
MODULES = (('hanger_tickets', '挂具批录入'),
 ('bath_lots', '槽液批窗'),
 ('deposit_factors', '浸镀因素'),
 ('thickness_tree', '厚差树'),
 ('gauge_bands', '测厚核验'),
 ('solution_mix', '槽液变化'),
 ('retest_bench', '台面复测'),
 ('coating_disposition', '镀层签认'))
DISPLAY = {'title': '镀层复测工作台',
 'object_name': '挂具批',
 'unit': 'μm',
 'role': '机加工电镀质检员',
 'endpoint': 'platebath',
 'identity': 'BATH CONTROL',
 'location': '三条槽线 · 厚度抽检',
 'visual': '挂具厚差直方图',
 'queue': '复测挂具记录',
 'resource': '测厚工位',
 'action': '分配厚度复测',
 'lane': 'L4',
 'field_title': '挂件测厚安排'}


def open_fixture(path=PRESET):
    document = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(document, dict) or not isinstance(document.get('records'), list):
        raise ValueError('样例必须包含 records 数组')
    if len(document['records']) > 2500:
        raise ValueError('单次导入最多处理 2500 条单据')
    return document


def stage_at(index, details, records, issues=()):
    code, title = MODULES[index]
    return {'key': code, 'title': title, 'summary': details, 'records': list(records), 'errors': list(issues)}


def rows_for(plan, scored, vectors, tree_choices=None):
    by_key = {item.key: item for item in scored}
    tree_choices = tree_choices or {}
    factor_names = ('平均电流密度', '单位面积安分', '偏离控制点', '滤芯负载', '超温暴露')
    order = []
    for job in plan.jobs:
        point = by_key[job.key]
        tree_choice = tree_choices.get(job.cohort)
        if tree_choice is None:
            tree_role, tree_name, tree_reason = ORIGINAL, '原树', '全班共用原厚差树'
            tree_reason_code = 'SHARED_BASELINE'
            tree_fingerprint = ''
        else:
            tree_role = tree_choice.tree_role
            tree_name = tree_choice.selected_tree
            tree_reason = tree_choice.reason
            tree_reason_code = tree_choice.reason_code
            tree_fingerprint = (tree_choice.candidate_fingerprint if tree_choice.uses_candidate
                                else tree_choice.baseline_fingerprint)
        tree_decision_view = {
            'tree': tree_name,
            'tree_name': tree_name,
            'role': tree_role,
            'tree_role': tree_role,
            'selected': CANDIDATE if tree_role == 'candidate' else ORIGINAL,
            'reason': tree_reason,
            'reason_code': tree_reason_code,
            'fingerprint': tree_fingerprint,
        }
        if len(point.contributions) == len(factor_names):
            reasons = sorted(zip(factor_names, point.contributions, strict=True), key=lambda val: (-abs(val[1]), val[0]))
            driver = ' · '.join(f'{key} {amount:+.2f}' for key, amount in reasons[:2])
        else:
            driver = ' · '.join(f'{amount:+.2f}' for amount in point.contributions)
        interval = ('–' if job.lower is None else f'{job.lower:.2f}–{job.upper:.2f}')
        order.append({'key': job.key, 'zone': job.cohort, 'estimate': job.estimate, 'interval': interval,
                      'state': job.state, 'cost': job.cost, 'reason': job.reason, 'evidence': job.summary,
                      'tree': tree_name, 'tree_role': tree_role, 'tree_id': tree_role,
                      'tree_name': tree_name,
                      'tree_fingerprint': tree_fingerprint, 'tree_reason': tree_reason,
                      'tree_decision': tree_decision_view,
                      'drivers': driver, 'missing': len(point.missing), 'hits': list(job.rule_hits),
                      'measurements': dict(zip(('amps', 'time_sec', 'ph_tenth', 'area_dm', 'filter_days', 'bath_c'), point.input_values, strict=True)),
                      'unmeasured': list(point.missing), 'operations': feature_service.business_factors(vectors[job.key])})
    return order


def comparison_rows(predictions):
    return [{'单号': point.key, '分组': point.cohort, '原始估计': round(point.score, 4),
             '补值字段': len(point.missing), '偏离特征': '、'.join(point.excursions) or '—'}
            for point in predictions[:14]]


def replay_metrics(report):
    result = [{'label': '回放实绩样本', 'value': report.count}, {'label': '回放绝对误差', 'value': report.mae}]
    return result


class ShiftDossier:
    def __init__(self, request, as_of):
        self.raw_forms = request
        self.calendar = replace(window_contract.WindowRule.standard(allow_censor=False),as_of=as_of)
        self.accepted = intake_service.load_samples(request,as_of)
        self.history = cohort_service.build_windows(self.accepted.entries,self.calendar)
        cohort_service.model_inputs(self.history)
        self.feature_stamp = feature_service.fit_features(self.history.train)
        self.prepared = feature_service.transform_windows(self.history,self.feature_stamp)
        self.forecaster = model_service.fit_model(self.prepared.train,self.feature_stamp.fingerprint)

    def grading(self):
        predictions = {}
        for name, points in self.prepared.segments():
            if name != 'train':
                predictions[name] = model_service.predict(self.forecaster,points,self.feature_stamp.fingerprint)
        checked = calibration_service.prepare_verification(predictions['calibration'])
        return checked, predictions

    def verification(self, observed, calibration):
        holdout = calibration_service.validate_predictions(observed['replay'],calibration)
        assignment = calibration_service.validate_predictions(observed['live'],calibration)
        prepared = self.prepared
        baseline = monitor_service.fit_baseline(prepared.train,self.feature_stamp.fingerprint)
        detection = monitor_service.scan_current(baseline,prepared.live,self.feature_stamp.fingerprint)
        return holdout, assignment, detection

    def approved_trees(self):
        """Fit the late-window challenger and approve one tree per zone.

        Replay labels are used only here.  Live outcomes never influence tree,
        calibration, or dispatch selection.
        """
        stamp = self.feature_stamp.fingerprint
        baseline_tree = self.forecaster
        candidate_error = None
        try:
            candidate_tree = model_service.fit_candidate_model(
                self.prepared.train, stamp, self.calendar.train)
        except ValueError as exc:
            candidate_tree = None
            candidate_error = f'候选树训练无效：{exc}'

        trees = {ORIGINAL: baseline_tree}
        if candidate_tree is not None:
            trees[CANDIDATE] = candidate_tree

        predictions = {}
        for role, tree in trees.items():
            predictions[role] = {
                name: model_service.predict(tree, points, stamp)
                for name, points in (
                    ('calibration', self.prepared.calibration),
                    ('replay', self.prepared.replay),
                    ('live', self.prepared.live),
                )
            }
        if candidate_tree is None:
            predictions[CANDIDATE] = predictions[ORIGINAL]

        replay_zones = {point.cohort for point in self.prepared.replay}
        live_zones = {point.cohort for point in self.prepared.live}
        decisions = model_service.approve_zone_trees(
            predictions[ORIGINAL]['replay'],
            predictions[CANDIDATE]['replay'],
            zones=replay_zones | live_zones,
            baseline_fingerprint=baseline_tree.fingerprint,
            candidate_fingerprint=candidate_tree.fingerprint if candidate_tree else '',
            unavailable_reason=candidate_error,
        )
        choices = model_service.decision_map(decisions)

        def role_for_zone(zone):
            decision = choices.get(zone)
            return CANDIDATE if decision is not None and decision.uses_candidate else ORIGINAL

        bands = {
            ORIGINAL: calibration_service.prepare_verification(predictions[ORIGINAL]['calibration']),
            CANDIDATE: calibration_service.prepare_verification(predictions[CANDIDATE]['calibration']),
        }

        def check_approved(point):
            role = role_for_zone(point.cohort)
            return calibration_service.check_point(point, bands[role])

        replay_scored = model_service.blend_predictions(
            self.prepared.replay, predictions[ORIGINAL]['replay'],
            predictions[CANDIDATE]['replay'], decisions)
        live_scored = model_service.blend_predictions(
            self.prepared.live, predictions[ORIGINAL]['live'],
            predictions[CANDIDATE]['live'], decisions)
        replay_checked = tuple(check_approved(point) for point in replay_scored)
        live_checked = tuple(check_approved(point) for point in live_scored)
        return {
            'trees': trees,
            'predictions': predictions,
            'decisions': decisions,
            'choices': choices,
            'role_for_zone': role_for_zone,
            'bands': bands,
            'replay_scored': replay_scored,
            'live_scored': live_scored,
            'replay_checked': replay_checked,
            'live_checked': live_checked,
            'candidate_error': candidate_error,
        }

    select_zone_trees = approved_trees
    tree_governance = approved_trees

    def seal(self, plan, mode):
        return audit_service.close_batch(self.raw_forms,self.accepted,self.history,plan,self.feature_stamp.fingerprint,self.forecaster.name,mode)


def execute(documents, capacity=12, mode='balanced', *, as_of=96):
    if type(as_of) is not int or as_of not in range(91,3651):
        raise ValueError('截至工日超出当前排班表')
    if not isinstance(documents,(tuple,list)) or not 1<=len(documents)<=2500:
        raise ValueError('需要 1 至 2500 份可识别单据')
    dossier = ShiftDossier(documents,as_of)
    governance = dossier.approved_trees()
    evaluated = governance['replay_checked']
    checked_live = governance['live_checked']
    fingerprint = dossier.feature_stamp.fingerprint
    drift_model = monitor_service.fit_baseline(dossier.prepared.train, fingerprint)
    drift = monitor_service.scan_current(drift_model,dossier.prepared.live,fingerprint)
    allocation = dispatch_service.plan_jobs(checked_live,drift.domain,capacity,mode)
    closed = dossier.seal(allocation,mode)
    intake,windows,state,features,kernel = dossier.accepted,dossier.history,dossier.feature_stamp,dossier.prepared,dossier.forecaster
    scored = governance['live_scored']
    choices = governance['choices']
    decisions = governance['decisions']
    performance = calibration_service.performance(evaluated)
    coverage = monitor_service.coverage_by_group(features.calibration,features.live)
    states = dict(closed.totals.states)
    overview = [
        {'label': '当班挂具批', 'value': len(allocation.jobs)},
        {'label': '已分派', 'value': states.get('已分派', 0)},
        {'label': '候补', 'value': states.get('候补', 0)},
        {'label': '暂停及人工判读', 'value': states.get('暂停', 0) + states.get('人工判读', 0)},
        {'label': '额度结余', 'value': allocation.balance},
    ]
    vectors = {item.key: item for item in features.live}
    row_list = rows_for(allocation, scored, vectors, choices)
    operating_rows = dispatch_service.operating_ledger(row_list)
    overtime = calibration_service.boundary_diagnostics(evaluated, 2.3)
    sector = calibration_service.sector_replay(evaluated, 2.3)
    operating_shift = monitor_service.shop_floor_shift(features.train, features.live)
    field_evidence = audit_service.sign_field_evidence(row_list, allocation)
    features_glance = feature_service.feature_evidence(state) + feature_service.measure_review(features)
    weight_rows = [{'量测': key, '取值': value} for key, value in kernel.evidence]
    ignored = [issue.evidence() for issue in intake.issues]
    tree_rows = [decision.evidence() for decision in decisions]
    original_replay_mae = whole_shift_mae(governance['predictions'][ORIGINAL]['replay'])
    candidate_replay_mae = whole_shift_mae(governance['predictions'][CANDIDATE]['replay'])
    approved_zone_count = sum(decision.uses_candidate for decision in decisions)
    if original_replay_mae is None or candidate_replay_mae is None:
        mae_preferred = ORIGINAL
    elif candidate_replay_mae < original_replay_mae:
        mae_preferred = CANDIDATE
    else:
        mae_preferred = ORIGINAL
    tree_policy = {
        'title': '每区用树和原因',
        'candidate_training': '候选树模型只使用拟合窗后半段的成熟单据',
        'candidate_train_count': (governance['trees'][CANDIDATE].parameters.sample_size
                                  if CANDIDATE in governance['trees'] else 0),
        'baseline_fingerprint': kernel.fingerprint,
        'candidate_fingerprint': (governance['trees'][CANDIDATE].fingerprint
                                  if CANDIDATE in governance['trees'] else ''),
        'candidate_train_span': [dossier.calendar.train.begin + (dossier.calendar.train.end-dossier.calendar.train.begin)//2,
                                 dossier.calendar.train.end],
        'comparison': '两棵树使用同一批成熟回放单比较，不使用当班实绩',
        'rule': '整班平均绝对误差越低越好；换树会多漏判超线挂具的分区继续用原树；分区误差打平或无超线实绩也用原树',
        'calibration': '当班估计和校准区间使用各分区获准树对应的校准残差，复测按该结果派单',
    }
    tree_global_row = {
        '作业区': '整班合计',
        '用树': f'分区获准：候选 {approved_zone_count} / {len(decisions)} 区',
        '两树整班MAE优选': '候选树' if mae_preferred == CANDIDATE else '原树',
        '原因': '整班平均绝对误差越低越好；换树安全拦截到分区，分区执行打平和无超线实绩保守规则',
        '成熟回放单': performance.count,
        '候选训练单': tree_policy['candidate_train_count'],
        '原树MAE': None if original_replay_mae is None else round(original_replay_mae, 6),
        '候选树MAE': None if candidate_replay_mae is None else round(candidate_replay_mae, 6),
        '获准后MAE': None if performance.mae is None else round(performance.mae, 6),
    }
    calibration_title = '、'.join(sorted({band.method for band in governance['bands'].values()}))
    details = [
        stage_at(0, f'接收 {intake.source_rows} 条，采用 {len(intake.entries)} 条', intake_service.preliminary_evidence(intake), ignored),
        stage_at(1, f'拟合 {len(windows.train)} 条，校准 {len(windows.calibration)} 条，回放 {len(windows.replay)} 条', cohort_service.window_evidence(windows) + cohort_service.readiness_evidence(windows, as_of)),
        stage_at(2, '特征转换版本 ' + state.fingerprint, features_glance),
        stage_at(3, f'{kernel.name} · {approved_zone_count}/{len(decisions)} 区获准使用候选树', [tree_global_row] + tree_rows + weight_rows + model_service.inspection_rows(kernel, features) + comparison_rows(scored)),
        stage_at(4, f'分树校准 {calibration_title} · {performance.status} · {performance.count} 条回放实绩', calibration_service.calibration_evidence(performance) + [overtime] + sector),
        stage_at(5, f'{drift.status} · {len(drift.domain)} 张单据需外推判读', monitor_service.shift_evidence(drift, coverage) + operating_shift),
        stage_at(6, f'本班占用 {allocation.capacity-allocation.balance} / {allocation.capacity} 个工位单位', dispatch_service.action_evidence(allocation) + dispatch_service.operating_group(checked_live, allocation)),
        stage_at(7, f'处置凭证 {closed.stamp} · 额度守恒', audit_service.reconciliation_evidence(closed) + field_evidence['执行业务单']),
    ]
    details[6]['operating_rows'] = operating_rows
    details[6]['operating_title'] = '挂件测厚安排'
    zone_tree_view = {
        decision.cohort: {
            'zone': decision.cohort,
            'cohort': decision.cohort,
            '分区': decision.cohort,
            'tree': decision.selected_tree,
            'tree_name': decision.selected_tree,
            'id': decision.tree_role,
            'tree_id': decision.tree_role,
            'tree_role': decision.tree_role,
            'selected': decision.selected,
            'reason_code': decision.reason_code,
            'reason': decision.reason,
            'replay_count': decision.replay_count,
            'over_line_actuals': decision.over_line_actuals,
            'baseline_mae': decision.baseline_mae,
            'candidate_mae': decision.candidate_mae,
            'baseline_misses': decision.baseline_misses,
            'candidate_misses': decision.candidate_misses,
            'fingerprint': (decision.candidate_fingerprint if decision.uses_candidate
                            else decision.baseline_fingerprint),
        }
        for decision in decisions
    }
    details[3]['tree_decisions'] = [decision.evidence() for decision in decisions]
    details[3]['tree_approvals'] = details[3]['tree_decisions']
    details[3]['zone_decisions'] = details[3]['tree_decisions']
    details[3]['tree_selection'] = details[3]['tree_decisions']
    details[3]['zone_tree_decisions'] = details[3]['tree_decisions']
    details[3]['tree_choices'] = details[3]['tree_decisions']
    details[3]['zone_trees'] = zone_tree_view
    details[3]['分区用树'] = zone_tree_view
    details[3]['每区用树和原因'] = zone_tree_view
    details[3]['tree_usage'] = zone_tree_view
    details[3]['tree_reasons'] = {zone: item['reason'] for zone, item in zone_tree_view.items()}
    details[3]['tree_assignments'] = zone_tree_view
    details[3]['approved_trees'] = zone_tree_view
    details[3]['tree_global'] = tree_global_row
    details[3]['global_tree_choice'] = mae_preferred
    details[3]['tree_audit_title'] = tree_policy['title']
    details[3]['tree_policy'] = tree_policy
    points = [{'label': row['key'], 'value': row['estimate'], 'state': row['state'], 'zone': row['zone'],
               'upper': row['interval'], 'cost': row['cost']} for row in sorted(row_list, key=lambda row: row['key'])]
    def estimate(vector):
        role = governance['role_for_zone'](vector.cohort)
        tree = governance['trees'].get(role, kernel)
        band = governance['bands'][role]
        return calibration_service.check_point(model_service.predict_one(tree, vector), band).estimate

    # Compare interventions against frozen features, model and calibration;
    # scenario estimates never overwrite the base ticket or its decision.
    for row in row_list:
        current = vectors[row['key']]
        row['alternatives'] = feature_service.render_interventions(current, state, estimate)
        row['joint_experiments'] = feature_service.render_joint_experiments(current,state,estimate)
    details[7]['records'].extend(audit_service.site_checklist(row_list))
    details[7]['records'].extend(audit_service.intervention_summary(row_list))
    overview_report = {'capacity' : capacity, 'mode': mode, 'as_of': as_of, 'sample_hash': closed.batch_hash,
              'policy_hash': closed.policy_hash, 'feature_stamp': state.fingerprint,
              'model': kernel.name, 'run_id': closed.stamp, 'object_name': DISPLAY['object_name'],
              'tree_policy': tree_policy,
              'tree_decisions': [decision.evidence() for decision in decisions],
              'tree_approvals': [decision.evidence() for decision in decisions],
              'zone_decisions': [decision.evidence() for decision in decisions],
              'tree_selection': [decision.evidence() for decision in decisions],
              'zone_tree_decisions': [decision.evidence() for decision in decisions],
              'tree_choices': [decision.evidence() for decision in decisions],
              'zone_trees': zone_tree_view,
              '分区用树': zone_tree_view,
              '每区用树和原因': zone_tree_view,
              'tree_usage': zone_tree_view,
              'tree_reasons': {zone: item['reason'] for zone, item in zone_tree_view.items()},
              'approved_trees': zone_tree_view,
              'tree_assignments': zone_tree_view,
              'tree_global': tree_global_row,
              'global_tree_choice': mae_preferred,
              'mae_preferred_tree': mae_preferred,
              'tree_audit_title': '每区用树和原因',
              'unit': DISPLAY['unit'], 'sections': details, 'flow_counts': list(states.items()),
              'measures': {'amps': ('槽电流', 'A'),
 'time_sec': ('浸镀历时', 's'),
 'ph_tenth': ('实测酸碱度', '0.1pH'),
 'area_dm': ('挂件总面积', 'dm²'),
 'filter_days': ('溶液滤芯使用', '天'),
 'bath_c': ('槽液温度', '℃')}, 'metrics': overview, 'performance': replay_metrics(performance), 'rows': row_list, 'series': points}
    return overview_report


def preview(capacity=12, mode='balanced'):
    fixture = open_fixture()
    return execute(fixture['records'], capacity, mode, as_of=fixture['as_of'])
