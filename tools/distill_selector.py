"""Fit a DFlash2 shortlist policy from greedy Direct teacher trajectories."""
import argparse
import json
from pathlib import Path
import numpy as np


def read(path):
    data = np.loadtxt(path, ndmin=2)
    if data.shape[1] != 52 or not np.isfinite(data).all():
        raise ValueError("expected four labels and sixteen finite candidate triples")
    words = data[:, 4:].reshape(-1, 16, 3)
    meta = data[:, :4]
    if (not np.equal(meta, meta.astype(int)).all() or (meta[:, 0] < 1).any()
            or (meta[:, 1:3] < 0).any() or (meta[:, 2] > 6).any()
            or meta[-1, 0] > len(data)):
        raise ValueError("invalid sequence, round or position")
    ids = np.column_stack((meta[:, 3], words[:, :, 0]))
    if (ids < 0).any() or (ids >= 248320).any() or not np.equal(ids, np.floor(ids)).all():
        raise ValueError("invalid Qwen4 token ID")
    if np.any(np.diff(np.sort(words[:, :, 0], axis=1), axis=1) == 0):
        raise ValueError("duplicate candidate")
    labels = words[:, :, 0] == meta[:, 3, None]
    # A later row can be labelled only when the raw predecessor was accepted.
    prev = None
    for row, truth, cand in zip(meta, labels, words):
        seq, rnd, pos = row[:3]
        if prev is None:
            valid = (seq, rnd, pos) == (1, 0, 0)
        elif pos:
            valid = prev == (seq, rnd, pos-1, True)
        else:
            valid = (seq, rnd) in ((prev[0], prev[1]+1), (prev[0]+1, 0))
        if not valid:
            raise ValueError("unverified or unordered draft prefix")
        best = np.lexsort((cand[:, 0], -np.sum(cand[:, 1:], axis=1)))[0]
        prev = seq, rnd, pos, bool(truth[best])
    first = np.broadcast_to(np.eye(16)[:2].T, (*labels.shape, 2))
    features = np.concatenate([words[:, :, 1:], first], axis=-1)
    return meta, features, words[:, :, 0], labels


def probabilities(logits):
    exps = np.exp(logits-logits.max(axis=1, keepdims=True))
    return exps / exps.sum(axis=1, keepdims=True)


def fit(x, labels, prior, penalty):
    # Ridge-regularized conditional cross entropy. In a two-class problem
    # the same Newton step learns the confidence link.
    coef = prior.copy()
    for _ in range(25):
        prob = probabilities(x @ coef)
        mean = np.einsum("ij,ijk->ik", prob, x)
        dx = x - mean[:, None, :]
        h = np.einsum("ij,ijk,ijl->kl", prob, dx, dx)
        grad = np.einsum("ij,ijk->k", prob - labels, x)
        step = np.linalg.solve(h+np.diag(penalty), grad+penalty*(coef-prior))
        coef -= step / max(1, np.linalg.norm(step))
        if np.max(np.abs(step)) < 1e-8:
            break
    return coef


def predict(x, words, labels, weights):
    logits = x @ weights
    best = np.lexsort((words, -logits), axis=1)[:, 0]
    hit = labels[np.arange(len(best)), best].astype(float)
    prob = probabilities(logits).max(axis=1)
    odds = np.log(prob / np.maximum(1-prob, 1.e-6*prob))
    return hit, odds


def distill(path, train, calibration):
    meta, features, words, labels = read(path)
    seq, _, position = meta[:, :3].T
    if not 0 < train < calibration < seq[-1]:
        raise ValueError("need separate fit, calibration and holdout requests")
    results, policy = [], []
    prior = np.array([1., 1., 0., 0.])
    bins = np.where(position == 0, 0, np.where(position < 3, 1, 2))
    for band in range(3):
        subset = bins == band
        use = subset & (seq <= train) & labels.any(axis=1)
        cal = subset & (seq > train) & (seq <= calibration)
        test = subset & (seq > calibration)
        if min(use.sum(), cal.sum(), test.sum()) < 4:
            raise ValueError("insufficient samples in position band")
        coef = fit(features[use], labels[use], prior, np.array([32., 32., 64., 64.]))
        coef[0] = np.clip(coef[0], .25, 4)
        coef[1:] = np.clip(coef[1:], -4, 4)
        def evaluate(mask, weights):
            return predict(features[mask], words[mask], labels[mask], weights)
        # Off-shortlist teacher labels count as misses for calibration.
        hit, odds = evaluate(cal, coef)
        xc = np.zeros((len(hit), 2, 2))
        xc[:, 1, 0], xc[:, 1, 1] = 1, odds
        link = fit(xc, np.stack([1-hit, hit], axis=1), np.array([0., 1.]), np.array([8., 8.]))
        link = np.clip(link, [-4., .1], [4., 4.])
        policy.append([*coef, *link])
        def metrics(w, offset=0, slope=1):
            y, z = evaluate(test, w)
            prob = 1/(1+np.exp(-offset-slope*z))
            return dict(correct=int(y.sum()), brier=float(np.mean((prob-y)**2)))
        results.append(dict(band=band, fit=int(use.sum()), calibration=int(cal.sum()),
                            holdout=int(test.sum()), reachable=int(labels[test].sum()),
                            original=metrics(prior), distilled=metrics(coef, *link)))
    return np.asarray(policy), results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--train", type=int, default=32)
    parser.add_argument("--calibration", type=int, default=40)
    args = parser.parse_args()
    weights, report = distill(args.trace, args.train, args.calibration)
    np.savetxt(args.output, weights, header="RCDFPOL1", comments="", fmt="%.9g")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
