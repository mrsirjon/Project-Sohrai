"""WER / CER with speaker-level bootstrap confidence intervals.

Clips from one speaker are not independent, so intervals resample *speakers*, not clips.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .text import VIEWS, norm_spelling, norm_strict


def edit_ops(ref: list[str], hyp: list[str]) -> tuple[int, int, int]:
    """Levenshtein alignment -> (substitutions, deletions, insertions)."""
    n, m = len(ref), len(hyp)
    dp = [list(range(m + 1))]
    for i in range(1, n + 1):
        prev, cur = dp[-1], [i] + [0] * m
        for j in range(1, m + 1):
            cur[j] = min(prev[j - 1] + (ref[i - 1] != hyp[j - 1]), prev[j] + 1, cur[j - 1] + 1)
        dp.append(cur)
    S = D = I = 0
    i, j = n, m
    while i or j:
        if i and j and dp[i][j] == dp[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            S += ref[i - 1] != hyp[j - 1]
            i, j = i - 1, j - 1
        elif i and dp[i][j] == dp[i - 1][j] + 1:
            D += 1
            i -= 1
        else:
            I += 1
            j -= 1
    return S, D, I


def corpus_wer(refs, hyps, norm=norm_strict) -> float:
    errors = words = 0
    for r, h in zip(refs, hyps):
        rw, hw = norm(r).split(), norm(h).split()
        errors += sum(edit_ops(rw, hw))
        words += len(rw)
    return 100 * errors / max(words, 1)


def _counts(ref: str, hyp: str):
    import jiwer  # fast C implementation, same S/D/I definition as edit_ops

    w = jiwer.process_words(ref, hyp or "")
    rc, hc = ref.replace(" ", ""), (hyp or "").replace(" ", "")
    c = jiwer.process_characters(rc, hc)
    return w.substitutions, w.deletions, w.insertions, c.substitutions + c.deletions + c.insertions, len(rc)


def score_set(name: str, refs, hyps, speakers, seed: int = 42, n_boot: int = 2000) -> list[dict]:
    """One row per scoring view: corpus WER/CER, S/D/I and a 95% speaker-bootstrap interval for WER."""
    rows = []
    for view, fn in VIEWS.items():
        per = []
        for r, h, s in zip(refs, hyps, speakers):
            rn, hn = fn(r), fn(h)
            if not rn:
                continue
            S, D, I, ec, nc = _counts(rn, hn)
            per.append((s, S + D + I, len(rn.split()), ec, nc, S, D, I))
        df = pd.DataFrame(per, columns=["spk", "ew", "nw", "ec", "nc", "S", "D", "I"])
        g = df.groupby("spk")[["ew", "nw"]].sum()
        draws = np.random.default_rng(seed).integers(0, len(g), size=(n_boot, len(g)))
        boot = 100 * g.ew.to_numpy()[draws].sum(1) / g.nw.to_numpy()[draws].sum(1)
        rows.append(dict(set=name, view=view, clips=len(df), speakers=len(g),
                         WER=100 * df.ew.sum() / df.nw.sum(),
                         WER_lo=np.percentile(boot, 2.5), WER_hi=np.percentile(boot, 97.5),
                         CER=100 * df.ec.sum() / df.nc.sum(),
                         S=int(df.S.sum()), D=int(df.D.sum()), I=int(df.I.sum())))
    return rows


def paired_bootstrap(name: str, refs, hyps_a, hyps_b, speakers, view_fn=norm_spelling,
                     seed: int = 42, n_boot: int = 2000) -> dict:
    """WER(b) - WER(a) on the same clips, with a paired 95% speaker-bootstrap interval.

    Negative = model b is better. If the whole interval is below 0, b is reliably better.
    """
    import jiwer

    per: dict[str, list[int]] = {}
    for r, a, b, s in zip(refs, hyps_a, hyps_b, speakers):
        rn = view_fn(r)
        if not rn:
            continue
        ea = jiwer.process_words(rn, view_fn(a) or "")
        eb = jiwer.process_words(rn, view_fn(b) or "")
        x = per.setdefault(s, [0, 0, 0])
        x[0] += ea.substitutions + ea.deletions + ea.insertions
        x[1] += eb.substitutions + eb.deletions + eb.insertions
        x[2] += len(rn.split())
    A = np.array(list(per.values()), dtype=float)
    draws = np.random.default_rng(seed).integers(0, len(A), size=(n_boot, len(A)))
    diff = 100 * (A[draws, 1].sum(1) - A[draws, 0].sum(1)) / A[draws, 2].sum(1)
    return dict(set=name, WER_a=100 * A[:, 0].sum() / A[:, 2].sum(), WER_b=100 * A[:, 1].sum() / A[:, 2].sum(),
                diff_b_minus_a=100 * (A[:, 1].sum() - A[:, 0].sum()) / A[:, 2].sum(),
                diff_lo=np.percentile(diff, 2.5), diff_hi=np.percentile(diff, 97.5), speakers=len(A))


def verdict(row: dict) -> str:
    if row["diff_hi"] < 0:
        return "better"
    if row["diff_lo"] > 0:
        return "worse"
    return "no clear difference (interval crosses 0)"
