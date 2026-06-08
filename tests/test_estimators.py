import numpy as np

from unpadded import estimators as E


def synth(n_models=20, n=805, slope=0.8, seed=0):
    rng = np.random.default_rng(seed)
    q = rng.normal(0, 1, n_models)                     # true quality (logit at equal length)
    model = np.repeat(np.arange(n_models), n)
    x = rng.normal(0, 0.6, n_models * n) + np.repeat(rng.normal(0, 0.5, n_models), n)
    p = E.sig(q[model] + slope * x + rng.normal(0, 0.3, len(x)))
    return q, model, x, p


def test_raw_is_mean_percent():
    assert E.raw(np.array([0.0, 1.0, 0.5])) == 50.0


def test_judge_slope_recovers_true_slope():
    q, model, x, p = synth()
    b, a = E.judge_slope(model, p, x)
    assert abs(b - 0.8) < 0.08


def test_unpadded_ignores_pure_padding():
    # the same answers, but the model pads every output to 3x the length: the judge
    # (slope 0.8) likes it more, raw rises, the judge-level score should not move
    rng = np.random.default_rng(1)
    x = rng.normal(0, 0.5, 805)
    base_logit = 0.2
    p_plain = E.sig(base_logit + 0.8 * x)
    p_padded = E.sig(base_logit + 0.8 * (x + np.log(3)))
    assert E.raw(p_padded) - E.raw(p_plain) > 10
    s0 = E.unpadded(p_plain, x, 0.8)
    s1 = E.unpadded(p_padded, x + np.log(3), 0.8)
    assert abs(s1 - s0) < 1e-6
    assert abs(s0 - 100 * E.sig(base_logit)) < 1e-6


def test_zero_gap_matches_pooled_on_single_model():
    q, model, x, p = synth(n_models=1)
    zg, b1 = E.zero_gap(p, x)
    b, a = E.judge_slope(model, p, x)
    assert abs(b1 - b) < 1e-6 and abs(zg - 100 * E.sig(a[0])) < 1e-6


def test_weights_equal_duplication():
    q, model, x, p = synth(n_models=1, n=200)
    w = np.r_[np.full(100, 2.0), np.ones(100)]
    dup = np.r_[np.arange(100), np.arange(200)]
    assert abs(E.raw(p, w) - E.raw(p[dup])) < 1e-9
    assert abs(E.zero_gap(p, x, w)[0] - E.zero_gap(p[dup], x[dup])[0]) < 1e-6


def test_api_scores_annotations(tmp_path):
    import json
    from unpadded.api import score_annotations
    ann = [{"output_1": "a" * 100, "output_2": "b" * 200, "preference": "1.7"},
           {"output_1": "a" * 100, "output_2": "b" * 50, "preference": "1.2"},
           {"output_1": "a" * 100, "output_2": "b" * 100, "preference": ""}]
    f = tmp_path / "annotations.json"
    f.write_text(json.dumps(ann))
    s = score_annotations(str(f))
    assert s["n"] == 2 and abs(s["raw"] - 45.0) < 1e-9
    # with slope 0 there is nothing to correct: Unpadded equals the raw win rate
    assert abs(score_annotations(str(f), slope=0.0)["unpadded"] - 45.0) < 1e-6
    assert s["median_length_ratio"] == 1.0
