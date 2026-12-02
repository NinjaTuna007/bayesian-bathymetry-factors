r"""Lit/shadow labels of range blocks, and the bins the intensity factors score.

Each side's bins are grouped into blocks of :math:`B` bins (`Theta.block`). A block is
labelled *lit* when its mean intensity over the floor without a seabed echo exceeds a threshold,

.. math::

    \ell_j = \Bigl[\tfrac{1}{B} \sum_{b \in j} \frac{y_b}{F_{c,j}} > T\Bigr],

with :math:`T` the :math:`1 - p_\mathrm{fa}` quantile of :math:`\mathrm{Gam}(BL, \text{mean } 1)`,
so a noise-only block is labelled lit with probability :math:`p_\mathrm{fa}` (`Theta.label_fa`).
The floor :math:`F_{c,j}` is measured from the water column by range (`measured_floor`,
`Theta.floor`); without it, it is the model's :math:`g_c(r_b) N_c`, which moves with the gain:
on real data a fitted gain that rose with range labelled nearly all of a side's far seabed
dark, which dropped it from the ping factor and left nothing to pull the gain back.
Labels come from the data and are held fixed while the depths are refined.

Blocks without a seabed echo are still lit at a rate :math:`p_0` from ringing, volume scatter and
spikes, measured from the water column by range (`water_column_lit_rate`). Labels in the echo's
gradual onset just before each first echo are left out (`onset_valid`). The labels are scored by the
horizon factor (`bbf.ping.horizon`), the lit blocks' bins by the ping factor.
"""
import jax.numpy as jnp
import numpy as np
from scipy.special import gammaincinv
from scipy.stats import gamma as gamma_dist

from bbf.ping.factor import background, bin_ranges, log_gain
from bbf.ping.theta import Theta


def threshold(theta: Theta) -> float:
    r"""Label threshold :math:`T` on the block-mean noise-relative intensity."""
    k = theta.block * theta.L
    return float(gammaincinv(k, 1.0 - theta.label_fa)) / k


def _blocks(x, block: int):
    """Block means of the last axis, dropping a partial last block."""
    n = x.shape[-1] // block
    return x[..., : n * block].reshape(*x.shape[:-1], n, block).mean(axis=-1)


def block_labels(y, theta: Theta, side: int, dr: float, offset=None) -> np.ndarray:
    r"""Lit (True) / shadow (False) label of each block (..., n_blocks) from measured intensities y (..., n_bins).

    Against the measured floor `Theta.floor` when set, else against the gain times the background.
    offset: the log transmit power of each ping (...), for a background that follows it
    (`bbf.ping.factor.background`); default zero.
    """
    st = theta.at(side)
    y = np.asarray(y, dtype=float)
    if theta.floor is not None:
        m = np.asarray(_blocks(y, theta.block))
        return m / _floor_side(theta, side, m.shape[-1]) > threshold(theta)
    r = bin_ranges(y.shape[-1], dr)
    g = np.exp(np.asarray(log_gain(r, st.gain_db)))
    off = 0.0 if offset is None else np.asarray(offset, dtype=float)[..., None]
    return np.asarray(_blocks(y / (g * np.asarray(background(theta, side, r, off))), theta.block)) > threshold(theta)


def _floor_side(theta: Theta, side: int, n_blocks: int) -> np.ndarray:
    """The measured floor (n_blocks,) of one side, continued at its last value."""
    f = np.asarray(theta.floor)[side]
    if len(f) < n_blocks:
        f = np.concatenate([f, np.full(n_blocks - len(f), f[-1])])
    return f[:n_blocks]


def measured_floor(ys: list, r0: list, theta: Theta, dr: float, onset: float = 1.5, smooth: float = 1.0,
                   min_count: int | None = None, min_frac: float = 0.5) -> np.ndarray:
    r"""Mean block intensity (2, n_blocks) without a seabed echo, by range, from the water column.

    ys: per pass (n, 2, n_bins) intensities; r0: per pass (n, 2) first echoes. Per side and
    block, the median over pings of the block means that end more than `onset` m before the
    ping-side's first echo, scaled to a mean by the median-to-mean ratio of
    :math:`\mathrm{Gam}(BL)` (medians keep fish and spikes out), smoothed over `smooth` m.
    Beyond the deepest water column seen, it continues at the median of the outer half of the
    measured range: no ping sees the noise behind the seabed's echo. A block needs `min_count`
    water-column pings (default 20, or half the pings when there are fewer) and at least
    `min_frac` of the pings with a first echo: the few pings still in the water column at
    longer ranges are mostly ones whose first echo was found late, and their "water column"
    there is seabed (on real port data it put the floor at the seabed's level beyond 22 m).
    """
    if min_count is None:
        min_count = min(20, max(1, sum(len(y) for y in ys) // 2))
    B = theta.block
    k = B * theta.L
    to_mean = k / float(gamma_dist.ppf(0.5, k))
    n_blocks = ys[0].shape[-1] // B
    rb = (np.arange(n_blocks) + 1.0) * B * dr  # block ends
    w = max(round(smooth / (B * dr)), 1)
    out = np.zeros((2, n_blocks))
    for c in (0, 1):
        means = np.concatenate([np.asarray(_blocks(np.asarray(y)[:, c], B)) for y in ys])
        wc = np.concatenate([rb[None, :] < np.asarray(r, float)[:, c][:, None] - onset for r in r0])
        vals = np.where(wc, means, np.nan)
        cnt = wc.sum(axis=0)
        n_echo = sum(int(np.isfinite(np.asarray(r, float)[:, c]).sum()) for r in r0)
        med = np.full(n_blocks, np.nan)
        ok = (cnt >= min_count) & (cnt >= min_frac * n_echo)
        med[ok] = np.nanmedian(vals[:, ok], axis=0) * to_mean
        idx = np.flatnonzero(ok)
        if len(idx) == 0:
            raise ValueError(f"side {c}: no water column with {min_count} pings to measure the floor")
        sm = np.exp(np.convolve(np.log(np.where(ok, med, 1.0)), np.ones(w), "same")
                    / np.maximum(np.convolve(ok.astype(float), np.ones(w), "same"), 1e-12))
        sm = np.where(ok, sm, np.nan)
        fill = float(np.nanmedian(sm[idx[len(idx) // 2]:idx[-1] + 1]))
        sm[idx[-1] + 1:] = fill
        sm[: idx[0]] = sm[idx[0]]
        out[c] = np.nan_to_num(sm, nan=fill)
    return out


def block_mask(labels, n_bins: int, block: int):
    """Per-bin mask (n_bins,) from block labels; bins past the last whole block are False."""
    labels = jnp.asarray(labels, dtype=bool)
    out = jnp.repeat(labels, block)
    return jnp.concatenate([out, jnp.zeros(n_bins - out.shape[0], dtype=bool)])


def noise_lit_rate(theta: Theta, side: int, n_blocks: int) -> np.ndarray:
    r"""Lit rate :math:`p_0` (n_blocks,) of blocks without a seabed echo: measured by range or from the spike rate."""
    if theta.wc_lit is None:
        st = theta.at(side)
        eps_block = 1.0 - (1.0 - st.eps) ** theta.block
        return np.full(n_blocks, eps_block + (1.0 - eps_block) * theta.label_fa)
    rate = np.asarray(theta.wc_lit)[side]
    if len(rate) < n_blocks:
        rate = np.concatenate([rate, np.full(n_blocks - len(rate), rate[-1])])
    return rate[:n_blocks]


def onset_valid(r0, n_blocks: int, block_dr: float, onset: float = 1.5, after: float = 0.0) -> np.ndarray:
    """Blocks (n, 2, n_blocks) to use: all but those within `onset` m before each ping-side's first echo r0 (n, 2)
    and, with `after`, within `after` m past it (the steep rise of the echo, whose prediction swings by orders of
    magnitude when the predicted onset shifts by a bin; the first-return factor carries that range).

    The echo starts gradually (beam width, off-plane seabed, near-bottom scatter), so labels
    there say little about where the seabed is; NaN r0 leaves every block valid.
    """
    rb = (np.arange(n_blocks) + 0.5) * block_dr
    r0 = np.asarray(r0, dtype=float)[..., None]
    return ~((rb >= r0 - onset) & (rb < r0 + after))


def water_column_lit_rate(labels: list, r0: list, block_dr: float, onset: float = 1.5, smooth: float = 1.0,
                          floor: float = 0.0) -> np.ndarray:
    """Measured lit rate (2, n_blocks) of blocks without a seabed echo, by range.

    Uses the water column of every ping-side: blocks ending more than `onset` m before its
    first echo r0. The rate is smoothed over `smooth` m; beyond the deepest water column
    observed, it continues at the median rate of the outer half of the observed range.
    labels: per pass (n, 2, n_blocks); r0: per pass (n, 2).
    """
    n_blocks = labels[0].shape[-1]
    rb = (np.arange(n_blocks) + 0.5) * block_dr
    out = np.zeros((2, n_blocks))
    w = max(round(smooth / block_dr), 1)
    for c in (0, 1):
        lit = np.zeros(n_blocks)
        cnt = np.zeros(n_blocks)
        for lab, r in zip(labels, r0):
            wc = rb[None, :] < (np.asarray(r)[:, c][:, None] - onset)
            lit += (lab[:, c] & wc).sum(axis=0)
            cnt += wc.sum(axis=0)
        k = np.convolve(lit, np.ones(w), "same")
        n = np.convolve(cnt, np.ones(w), "same")
        seen = n >= 20
        rate = np.where(seen, k / np.maximum(n, 1), np.nan)
        idx = np.flatnonzero(seen)
        if len(idx) == 0:
            out[c] = floor
            continue
        far = rate[idx[len(idx) // 2]:idx[-1] + 1]
        fill = float(np.nanmedian(far))
        rate[idx[-1] + 1:] = fill
        rate[: idx[0]] = rate[idx[0]]
        out[c] = np.clip(np.nan_to_num(rate, nan=fill), floor, 0.95)
    return out


def ping_use(labels, n_bins: int, block: int, valid=None):
    """Bins (2, n_bins) the ping factor scores: those in lit blocks.

    labels: (2, n_blocks) from `block_labels`; valid: (2, n_blocks) blocks to use at all (see
    `onset_valid`). Shadow blocks are scored by the shadow factor instead, so each intensity
    enters one likelihood term.
    """
    lit = np.asarray(labels, dtype=bool)
    if valid is not None:
        lit = lit & np.asarray(valid, dtype=bool)
    return np.stack([np.asarray(block_mask(lit[c], n_bins, block)) for c in (0, 1)])
