"""Compare Bayesian averaging of manifest contexts against matched fixed backoffs."""
import json

import numpy as np
import pandas as pd
from scipy.special import betaln, logsumexp
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from rebuild_reserved_order_models_d02 import OUT as CLEAN, TAGS
from route_archived_corrections_on_later_bookings_d02 import OUT as HISTORY
from scored_missing_receipts_d01 import load


OUT = ART / 'dec02_average_manifest_context_trees'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/average_manifest_context_trees_d02.json'
PAPER = 'https://doi.org/10.1109/18.382012'
ARMS = ('deepest', 'fixed_backoff', 'bayesian')
STOP = .35


def discretize(frame, group):
    cabin = frame.Cabin.str.split('/', expand=True)
    deck = cabin[0].fillna('?').to_numpy(str)
    lane = (cabin[0] + cabin[2]).fillna('?').to_numpy()
    age = frame.Age.fillna(-10.).to_numpy()
    berth = pd.to_numeric(cabin[1]).to_numpy()
    bills = frame[FEES].fillna(0.).to_numpy(float)
    retail = bills[:, [1, 2]].sum(1)
    personal = bills[:, [0, 3, 4]].sum(1)
    positive = bills > 0.
    asleep = frame.CryoSleep.eq(True).to_numpy()
    awake = frame.CryoSleep.eq(False).to_numpy()
    mixed = awake & (retail > 0) & (personal > 0)
    sleep = asleep & ~positive.any(1)
    booking = pd.Series(group)
    group_size = booking.map(booking.value_counts()).to_numpy()

    def has_companion(values):
        return (pd.Series(values).groupby(booking).transform('sum').to_numpy() - values) > 0

    burden = np.log1p(personal) - np.log1p(retail)
    burden_detail = np.log1p(bills[:, [0, 3, 4]].max(1)) - np.log1p(bills[:, [1, 2]].max(1))
    flags = np.log1p(bills.max(1))
    data = dict(behavior=np.select((sleep, mixed, ~positive.any(1), retail == 0., personal == 0.), (1, 2, 3, 4, 5), 6),
                burden=np.digitize(burden, [-6., -3., -1., -.15, .15, 1., 3., 6.]),
                burden_detail=np.digitize(burden_detail, [-4., -1.3, -.1, .1, 1.3, 4.]),
                charges=np.digitize(flags, [.01, 3., 5.5, 7., 8.5]), dominant=np.where(flags > 0, bills.argmax(1), 5),
                retail_bins=np.digitize(np.log1p(retail), [.01, 4.5, 6., 7.5]),
                personal_bins=np.digitize(np.log1p(personal), [.01, 4.5, 6., 7.5]),
                charged_services=positive.sum(1), charge_missing=frame[FEES].isna().sum(axis=1).clip(upper=2).to_numpy(),
                sleep_status=np.select((asleep, awake), (0, 1), 2),
                deck=deck, side=cabin[2].fillna('?').to_numpy(), order_fifth=group // 2000,
                age=np.digitize(age, [-1., 12., 18., 26., 38., 55.]),
                group_size=np.minimum(group_size, 4), peer_activity=2 * has_companion(asleep) + has_companion(mixed),
                home=frame.HomePlanet.fillna('?').to_numpy(), destination=frame.Destination.fillna('?').to_numpy(),
                vip=np.select((frame.VIP.eq(True), frame.VIP.eq(False)), (1, 0), 2))
    encoded = {name: pd.factorize(values, sort=True)[0] for name, values in data.items()}
    return encoded, (lane, berth), (deck == 'G') & sleep, (deck == 'F') & mixed


def berth_quarters(lane, berth, train, rows):
    quarters = np.zeros(len(rows), dtype=int)
    for key in np.unique(lane[train]):
        sample = berth[train[lane[train] == key]]
        sample = np.unique(sample[np.isfinite(sample)])
        if not len(sample):
            continue
        ask = (lane[rows] == key) & np.isfinite(berth[rows])
        rank = (np.searchsorted(sample, berth[rows[ask]], side='right') - .5) / len(sample)
        quarters[ask] = 1 + np.digitize(rank, [.25, .5, .75])
    return quarters


STAGES = (
    ('behavior', 'sleep_status', 'burden', 'deck'),
    ('behavior', 'sleep_status', 'burden_detail', 'home', 'deck'),
    ('deck', 'burden', 'dominant', 'personal_bins', 'retail_bins', 'home', 'age'),
    ('age', 'side', 'berth_quarter', 'peer_activity', 'charged_services', 'charges', 'destination'),
    ('order_fifth', 'berth_quarter', 'group_size', 'charge_missing', 'destination', 'vip'),
)


def context_model(fields, y, training, query, stages=STAGES):
    width = {name: int(values.max()) + 1 for name, values in fields.items()}
    prior_mass = betaln(.5, .5)
    statistics = dict(nodes=0, evaluated_splits=0, pruning_probabilities=[])

    def visit(train, q, depth, used):
        size = len(train)
        successes = y[train].sum()
        root_p = (successes + .5) / (size + 1.)
        base_evidence = betaln(successes + .5, size - successes + .5) - prior_mass
        root_score = np.full((len(q), len(ARMS)), root_p)
        statistics['nodes'] += 1
        if depth == len(stages) or size < 30:
            return base_evidence, root_score

        predictions = []
        evidences = []
        for name in stages[depth]:
            if name in used:
                continue
            values = fields[name]
            counts = np.bincount(values[train], minlength=width[name])
            rare = counts < 9
            split_t = np.where(rare[values[train]], width[name], values[train])
            seen = np.unique(split_t)
            if len(seen) < 2:
                continue
            split_q = np.where(rare[values[q]], width[name], values[q])
            child_scores = np.full_like(root_score, .5)
            child_evidence = 0.
            for child in seen:
                select = split_q == child
                log_marginal, estimate = visit(train[split_t == child], q[select], depth + 1, used | {name})
                child_evidence += log_marginal
                child_scores[select] = estimate
            evidences.append(child_evidence)
            predictions.append(child_scores)
        if not evidences:
            return base_evidence, root_score

        estimates = np.stack(predictions)
        statistics['evaluated_splits'] += len(evidences)
        log_weights = np.r_[base_evidence + np.log(STOP), np.array(evidences) + np.log((1. - STOP) / len(evidences))]
        total = logsumexp(log_weights)
        posterior = np.exp(log_weights - total)
        if len(q):
            statistics['pruning_probabilities'].append([float(posterior[0]), len(q), depth])
        deepest = estimates[:, :, 0].mean(0)
        fixed = STOP * root_p + (1. - STOP) * estimates[:, :, 1].mean(0)
        adaptive = posterior[0] * root_p + posterior[1:] @ estimates[:, :, 2]
        return total, np.column_stack((deepest, fixed, adaptive))

    evidence, probabilities = visit(training, query, 0, set())
    details = np.array(statistics.pop('pruning_probabilities')).reshape(-1, 3)
    by_depth = [dict(depth=i, posterior_stop=float(np.average(p, weights=w)))
                for i in range(len(stages)) for p, w in [details[details[:, 2] == i, :2].T] if len(p)]
    return probabilities, statistics | dict(log_marginal=float(evidence), pruning=by_depth)


def run():
    ids, y, parent, known, late, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{part}.csv', usecols=lambda c: c != 'Name')
                       for part in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(ids, frame.PassengerId)
    np.testing.assert_array_equal(y, frame.Transported.iloc[:n])
    with np.load(CLEAN / 'design.npz') as clean:
        np.testing.assert_array_equal(clean['ids'], ids)
        np.testing.assert_array_equal(clean['y'], y)
        group, reserved, folds = (clean[name] for name in ('group', 'reserved', 'folds'))
    assert reserved[n:].all() and reserved[np.flatnonzero(late)].all()
    x, physical, g_sleep, f_mixed = discretize(frame.drop(columns='Transported'), group)
    OUT.mkdir(exist_ok=True)
    output = {}
    for tag, fold in zip(TAGS, folds, strict=True):
        estimates = np.full((len(ids), len(ARMS)), np.nan)
        sizes = []
        for k in range(5):
            train = np.flatnonzero(~reserved[:n] & (fold[:n] != k))
            q = np.flatnonzero(fold == k)
            assert not np.isin(group[train], group[q]).any() and not reserved[train].any()
            rows = np.r_[train, q]
            fields = {name: values[rows] for name, values in x.items()}
            fields['berth_quarter'] = berth_quarters(*physical, train, rows)
            estimates[q], model_log = context_model(fields, y[train], np.arange(len(train)), np.arange(len(train), len(rows)))
            sizes.append(dict(fold=k, training=len(train), queried=len(q), **model_log))
        assert np.isfinite(estimates).all()
        with np.load(CLEAN / f'{tag}.npz') as stack:
            np.testing.assert_array_equal(stack['fold'], fold)
            clean_prob = stack['sources'][:, :2].mean(1)
        # Fixed equal blends compare equivalent probability combinations without a fitted gate.
        combined = np.column_stack((estimates, clean_prob, .5 * (estimates + clean_prob[:, None])))
        output[tag] = combined, sizes
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, probability=combined, fold=fold, group=group)
        print('Fitted', tag, flush=True)

    with np.load(HISTORY / 'actions.npz') as old:
        for key, value in (('ids', ids), ('y', y), ('parent', parent)):
            np.testing.assert_array_equal(old[key], value)
        untouched = ~old['full'].any(1)
    wrong = parent[:n] != y
    uncovered = known & persistent[:n] & untouched[:n]
    scopes = dict(all=known, late=late, common=known & common[:n], persistent=known & persistent[:n],
                  uncovered=uncovered, late_uncovered=uncovered & late,
                  uncovered_g_sleep=uncovered & g_sleep[:n] & parent[:n],
                  uncovered_f_mixed=uncovered & f_mixed[:n] & ~parent[:n])
    for name, size in (('uncovered', 482), ('uncovered_g_sleep', 135), ('uncovered_f_mixed', 116)):
        assert (scopes[name] & wrong).sum() == size

    def assessment(flag):
        return {name: count(flag[:n], scope, wrong) for name, scope in scopes.items()} | {'test': int(flag[n:].sum())}

    modes = ARMS + ('clean_tree',) + tuple(f'blend_{name}' for name in ARMS)
    results, changes = {}, []
    for tag, (score, model_log) in output.items():
        calls = score >= .5
        decisions = dict(zip(modes, (calls != parent[:, None]).T, strict=True))
        decisions['bayesian_only'] = decisions['bayesian'] & ~decisions['deepest'] & ~decisions['fixed_backoff']
        decisions['blend_bayesian_only'] = decisions['blend_bayesian'] & ~decisions['blend_deepest'] & ~decisions['blend_fixed_backoff']
        changes.append(decisions)
        right = calls[:n] == y[:, None]
        probabilities = score[:n].clip(.00001, .99999)
        loss = -np.where(y[:, None], np.log(probabilities), np.log1p(-probabilities))
        treatments = (('bayesian', 'deepest'), ('bayesian', 'fixed_backoff'), ('blend_bayesian', 'blend_deepest'),
                      ('blend_bayesian', 'blend_fixed_backoff'), ('blend_bayesian', 'clean_tree'))
        net = {}
        for treatment, control in treatments:
            difference = right[:, modes.index(treatment)].astype(int) - right[:, modes.index(control)]
            net[f'{treatment}_over_{control}'] = {name: int(difference[scope].sum()) for name, scope in scopes.items()}
        results[tag] = dict(correct=dict(zip(modes, right[known].sum(0).tolist(), strict=True)),
                            late_correct=dict(zip(modes, right[late].sum(0).tolist(), strict=True)),
                            log_loss=dict(zip(modes, loss[known].mean(0).tolist(), strict=True)),
                            late_log_loss=dict(zip(modes, loss[late].mean(0).tolist(), strict=True)),
                            moves={name: assessment(flag) for name, flag in decisions.items()}, matched_net=net, fit=model_log)
        print(tag, 'accuracy counts', results[tag]['correct'], 'Bayesian only', results[tag]['moves']['bayesian_only'], flush=True)
    repeated = {name: np.count_nonzero([action[name] for action in changes], axis=0) >= 2 for name in changes[0]}
    np.savez_compressed(OUT / 'actions.npz', ids=ids, y=y, parent=parent, modes=modes, **repeated)
    repeated_summary = {name: assessment(flag) for name, flag in repeated.items()}
    REPORT.write_text(json.dumps(dict(reference=59199611, paper=PAPER, modes=modes, base_correct=int((known & ~wrong).sum()),
        cohort_rows={name: int(scope.sum()) for name, scope in scopes.items()},
        cohort_errors={name: int((scope & wrong).sum()) for name, scope in scopes.items()}, splits=results,
        repeated=repeated_summary, method='Generalize context-tree weighting to fixed ordered sets of multiway manifest '
               'splits. Each stopping node integrates a Bernoulli likelihood against a Jeffreys beta prior. At each '
               'level, recursively combine the stop option and multiple allowable splits by posterior probability. '
               'The fixed backoff and deepest controls use the same split options, support restrictions and leaf '
               'posteriors, with label-independent weights. Fit berth cutpoints against observed training bookings '
               'only. All models exclude whole query and reserved bookings and receive only the current fitting labels. '
               'The clean tree blend uses a fixed 50/50 probability mean with already rebuilt nested raw tree models. '
               'No old confidence or passenger name enters the model. The scored parent and archived correction bank '
               'are used only in evaluation. The native context model uses the same full early training population '
               'for reserved predictions in each protocol. Prior experiments observed aggregate results from the late cohort.'), indent=2) + '\n')
    print('Repeated', repeated_summary, flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
