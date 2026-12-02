import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import gamma as gamma_dist

from bbf import mesh as M
from bbf.ping import factor as F
from bbf.ping import render as Rn
from bbf.ping import shadow as Sh
from bbf.ping.theta import STARBOARD, Theta

DEPTH, SONAR_Z = 20.0, -5.0
N_BINS, DR = 800, 0.05
U = Rn.u_grid(N_BINS, DR, du=0.01)
LEVEL = jnp.array([0.0, 0.0, SONAR_Z, 0.0, 0.0, 0.0])


def make_theta(eps=0.02):
    return Theta(noise=1e-7, L=0.5, eps=eps, eta=1e-3, zeta=1e-3, ell=1.0,
                 log_kappa_mean=0.0, log_kappa_std=1.0, gain_db=[[0.0, 0.1, 2.0], [0.0, 0.05, 3.0]])


def simulate(theta, side, S, log_kappa, rng):
    I_bar, I_sp = (np.asarray(a) for a in F.predicted(jnp.asarray(S), log_kappa, theta, side, DR))
    spike = rng.random(S.shape) < theta.at(side).eps
    main = gamma_dist.rvs(theta.L, scale=I_bar / theta.L, random_state=rng)
    return np.where(spike, gamma_dist.rvs(1.0, scale=I_sp, random_state=rng), main)


def test_false_alarm_rate_on_noise():
    th = make_theta(eps=1e-12)
    rng = np.random.default_rng(0)
    n = 8 * 20000
    y = simulate(th, STARBOARD, np.zeros(n), 0.0, rng)
    rate = Sh.block_labels(y, th, STARBOARD, DR).mean()
    assert rate == pytest.approx(th.label_fa, abs=4 * np.sqrt(th.label_fa / 20000))


def detection(S, th, side, floor=None, gain=None):
    r"""Lit probability :math:`\epsilon_B + (1 - \epsilon_B) D(m)` of blocks of constant S at :math:`\kappa = 1`.

    :math:`D(m)` is the chance a :math:`\mathrm{Gam}(BL)` block mean with mean :math:`m = 1 + S / N` (relative to
    the noise) passes the threshold, and :math:`\epsilon_B` the chance a spike lights the block. With `floor` :math:`F`
    the bins' noise is the floor itself and the echo is gained, :math:`m = 1 + g S / F`, with g the bins' gain
    (default 1); the floor is constant across the blocks.
    """
    from scipy.special import gammaincc
    k = th.block * th.L
    gS = np.asarray(S) * (1.0 if gain is None else np.asarray(gain))
    m = 1 + gS.reshape(-1, th.block).mean(axis=1) / (th.at(side).noise if floor is None else floor)
    eps_b = 1 - (1 - th.at(side).eps) ** th.block
    return eps_b + (1 - eps_b) * gammaincc(k, k * Sh.threshold(th) / m)


def test_detection_matches_simulation_and_rises_with_snr():
    """With S constant within blocks the block mean's law is exact, so the labels' lit rate is predicted."""
    th = make_theta()
    rng = np.random.default_rng(1)
    n_blocks = 4000
    for snr in (0.0, 0.5, 2.0, 8.0):
        S = np.full(8 * n_blocks, snr * th.at(STARBOARD).noise)  # :math:`\kappa = 1`
        y = simulate(th, STARBOARD, S, 0.0, rng)
        observed = Sh.block_labels(y, th, STARBOARD, DR).mean()
        predicted = float(detection(S, th, STARBOARD).mean())
        assert observed == pytest.approx(predicted, abs=0.03)
    assert detection(np.zeros(8), th, STARBOARD)[0] == pytest.approx(Sh.noise_lit_rate(th, STARBOARD, 1)[0], rel=1e-9)
    p = [float(detection(np.full(8, s * 1e-7), th, STARBOARD)[0]) for s in (0, 1, 3, 10, 30)]
    assert np.all(np.diff(p) > 0)


def test_labels_against_the_floor_match_the_detection_of_the_gained_echo():
    """Against a measured floor (not the gain times the background), with the echo gained and spikes: the labels' lit
    rate is the detection probability of the block mean relative to the floor, and it does not move with the gain."""
    import dataclasses
    th = dataclasses.replace(make_theta(), floor=np.full((2, 100), 3e-7))
    st = th.at(STARBOARD)
    rng = np.random.default_rng(8)
    n_blocks = 3000
    r = F.bin_ranges(8 * n_blocks, DR)
    g = np.exp(np.asarray(F.log_gain(r, st.gain_db)))
    for level in (0.0, 3e-7, 1e-6):  # the gained echo's level: from no echo to mostly lit
        S = np.full(8 * n_blocks, level / g.mean())
        # data whose noise is the floor itself (not g N), plus the gained echo; spikes far above it
        spike = rng.random(S.size) < st.eps
        y = np.where(spike, rng.exponential(1e-4, S.size), rng.gamma(th.L, (g * S + 3e-7) / th.L))
        observed = Sh.block_labels(y, th, STARBOARD, DR).mean()
        predicted = float(detection(S, th, STARBOARD, floor=3e-7, gain=g).mean())
        assert observed == pytest.approx(predicted, abs=0.03)
        if level == 0.0:  # no echo: the noise lit rate
            assert predicted == pytest.approx(Sh.noise_lit_rate(make_theta(), STARBOARD, 1)[0], rel=1e-9)
        if level > 0.0:
            assert 0.2 < predicted < 0.95  # the range where the comparison says something
        # the labels are the floor's: a steeper gain law in theta changes none of them
        steep = dataclasses.replace(th, gain_db=np.array([[0.0, 2.0, 0.0], [0.0, 2.0, 0.0]]))
        np.testing.assert_array_equal(Sh.block_labels(y, steep, STARBOARD, DR), Sh.block_labels(y, th, STARBOARD, DR))


def test_onset_valid_leaves_out_the_onset_and_the_rise_after_the_first_echo():
    """`onset_valid`: blocks within `onset` m before the first echo and, with `after`, within `after` m past it are left
    out; a NaN first echo leaves every block valid."""
    nb, bdr = 40, 0.5
    rb = (np.arange(nb) + 0.5) * bdr
    r0 = np.array([[10.0, np.nan], [6.3, 14.0]])
    for after in (0.0, 1.0, 2.5):
        valid = Sh.onset_valid(r0, nb, bdr, onset=1.5, after=after)
        assert valid.shape == (2, 2, nb)
        for t in range(2):
            for c in (0, 1):
                if np.isnan(r0[t, c]):
                    assert valid[t, c].all()
                    continue
                out = (rb >= r0[t, c] - 1.5) & (rb < r0[t, c] + after)
                np.testing.assert_array_equal(valid[t, c], ~out)
    # after = 0 is the onset alone; a longer after only removes more
    base = Sh.onset_valid(r0, nb, bdr, onset=1.5)
    np.testing.assert_array_equal(base, Sh.onset_valid(r0, nb, bdr, onset=1.5, after=0.0))
    more = Sh.onset_valid(r0, nb, bdr, onset=1.5, after=1.0)
    assert not (more & ~base).any() and (base & ~more).sum() == 3 * 2  # three finite echoes, 1 m of 0.5 m blocks past each
    np.testing.assert_array_equal(np.flatnonzero(~more[0, 0]), np.flatnonzero((rb >= 8.5) & (rb < 11.0)))


def test_ping_use_combines_labels_and_valid():
    labels = np.array([[True, False, True], [False, True, True]])
    use = Sh.ping_use(labels, 26, 8)
    assert use.shape == (2, 26)
    assert use[0, :8].all() and not Sh.ping_use(labels, 26, 8, valid=~labels).any()
    assert not use[0, 8:16].any() and use[0, 16:24].all() and not use[:, 24:].any()
    assert not use[1, :8].any() and use[1, 8:24].all()


def test_noise_lit_rate_measured_or_from_the_spike_rate():
    import dataclasses
    th = make_theta()
    eps_b = 1 - (1 - th.at(0).eps) ** th.block
    np.testing.assert_allclose(Sh.noise_lit_rate(th, 0, 10), eps_b + (1 - eps_b) * th.label_fa, rtol=1e-12)
    th = dataclasses.replace(th, wc_lit=np.stack([np.linspace(0.5, 0.0, 10), np.full(10, 0.03)]))
    np.testing.assert_allclose(Sh.noise_lit_rate(th, 0, 10), np.linspace(0.5, 0.0, 10), atol=1e-12)
    # beyond the measured range the last rate continues
    assert Sh.noise_lit_rate(th, 1, 15)[-1] == pytest.approx(0.03)


def test_water_column_lit_rate_recovers_profile():
    rng = np.random.default_rng(6)
    n, nb, bdr = 400, 100, 0.4
    rb = (np.arange(nb) + 0.5) * bdr
    true = np.where(rb < 4, 0.6, 0.02)  # ringing near the sonar, quiet water beyond
    r0 = np.stack([rng.uniform(15, 25, n), rng.uniform(15, 25, n)], axis=1)
    lab = rng.random((n, 2, nb)) < true
    lab |= rb[None, None, :] >= r0[..., None]  # seabed beyond the first echo is lit
    rate = Sh.water_column_lit_rate([lab], [r0], bdr, onset=1.0, smooth=0.4)
    assert rate.shape == (2, nb)
    np.testing.assert_allclose(rate[:, (rb > 0.5) & (rb < 3.5)], 0.6, atol=0.06)
    np.testing.assert_allclose(rate[:, (rb > 6) & (rb < 12)], 0.02, atol=0.02)
    np.testing.assert_allclose(rate[:, rb > 30], 0.02, atol=0.02)  # beyond any water column: the quiet level
    valid = Sh.onset_valid(r0, nb, bdr, onset=1.0)
    t = 0
    zone = (rb >= r0[t, 0] - 1.0) & (rb < r0[t, 0])
    assert not valid[t, 0, zone].any() and valid[t, 0, ~zone].all()


def test_seabed_above_the_waterline_returns_nothing():
    import dataclasses
    m = M.build(-30.0, 30.0, -10.0, 10.0, h=1.0, origin=(0.0, 0.0))
    d = jnp.full(m.n_vertices, DEPTH)  # seabed at z = -20 (z_ref 0)
    th = make_theta()
    wet, dry = (np.asarray(jax.jit(lambda d, t=t: Rn.unit_intensity(m, d, LEVEL, STARBOARD, t, U, N_BINS, DR))(d))
                for t in (th, dataclasses.replace(th, z_water=-25.0)))  # compiled: op by op compiles every op
    assert wet.sum() > 0 and dry.sum() == 0


def test_measured_floor_recovers_a_falling_noise_profile():
    """Noise that falls with range (as port's water column does) is measured, and labels against it hit p_fa."""
    import dataclasses
    th = make_theta(eps=1e-12)
    rng = np.random.default_rng(7)
    n, nb, B = 400, 100, th.block
    r_bin = np.arange(nb * B) * DR
    floor_true = 1e9 * np.exp(-r_bin / 2.0) + 2e8  # intensity units, no gain applied
    r0 = np.stack([rng.uniform(3.5, 4.8, n), rng.uniform(3.5, 4.8, n)], axis=1)
    y = rng.gamma(th.L, floor_true / th.L, size=(n, 2, nb * B))
    y = np.where(r_bin[None, None, :] >= r0[..., None], y + 1e11, y)  # seabed beyond the first echo
    F = Sh.measured_floor([y], [r0], th, DR, onset=0.5, smooth=0.4)
    blk_true = floor_true[: nb * B].reshape(nb, B).mean(1)
    rb_end = (np.arange(nb) + 1) * B * DR
    seen = rb_end < 3.0  # water column of every ping
    np.testing.assert_allclose(F[:, seen], np.broadcast_to(blk_true[seen], (2, seen.sum())), rtol=0.12)
    thf = dataclasses.replace(th, floor=F)
    noise = rng.gamma(th.L, floor_true / th.L, size=(4000, nb * B))[:, : 3 * B]
    rate = Sh.block_labels(noise, thf, 0, DR).mean()
    assert rate == pytest.approx(th.label_fa, abs=0.01)
    # labels no longer move with the gain
    steep = dataclasses.replace(thf, gain_db=np.array([[0.0, 2.0, 0.0], [0.0, 2.0, 0.0]]))
    np.testing.assert_array_equal(Sh.block_labels(y[:5, 0], thf, 0, DR), Sh.block_labels(y[:5, 0], steep, 0, DR))
