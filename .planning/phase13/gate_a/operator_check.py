"""Gate A CPU mathematical examples only; not a model runtime implementation."""
import json
import numpy as np

EPS = np.finfo(np.float32).eps


def fit(r, gamma=1.0):
    r = np.asarray(r, dtype=np.float32)
    if not np.isfinite(r).all() or not np.isfinite(gamma) or gamma < 0:
        raise ValueError("nonfinite input or invalid gamma")
    _, s, vt = np.linalg.svd(r, full_matrices=False)
    if not s.size or s[0] == 0:
        return s, vt, 0.0, np.zeros_like(s), 0.0
    lam = min(0.5, max(0.0, 1.0 - (float(s[1]) / float(s[0]) if len(s) > 1 else 0.0)))
    if gamma == 0:
        return s, vt, float(s[0]), np.zeros_like(s), lam
    # Normalize before float64 cumulative sum; SVD remains reduced FP32.
    q = s.astype(np.float64) / float(s[0])
    cumulative = np.cumsum(q, dtype=np.float64)
    tau_q = None
    for j in range(1, len(s) + 1):
        candidate = cumulative[j - 1] / (gamma + j)
        if candidate >= (q[j] if j < len(s) else 0.0):
            tau_q = candidate
            break
    tau = float(tau_q * float(s[0]))
    coeff = np.zeros_like(s)
    active = s.astype(np.float64) > tau
    coeff[active] = 1.0 - tau / s[active].astype(np.float64)
    return s, vt, tau, coeff, lam


def apply(d, bank, mode):
    d = np.asarray(d, dtype=np.float32)
    if not np.isfinite(d).all():
        raise ValueError("nonfinite target")
    s, vt, _, coeff, lam = bank
    if mode == "A":
        return d - lam * np.dot(d, vt[0]) * vt[0] if s.size else d.copy()
    b = d - (coeff * (vt @ d)) @ vt
    if mode == "B":
        return b
    norm = np.linalg.norm(d.astype(np.float64))
    return d * (np.linalg.norm(b.astype(np.float64)) / norm) if norm else d.copy()


def close(actual, expected, scale=1.0):
    np.testing.assert_allclose(actual, expected, rtol=32 * EPS, atol=32 * EPS * max(scale, np.finfo(np.float32).tiny))


def main():
    checks = []
    z = fit(np.zeros((3, 3)))
    for mode in ("A", "B", "B-MN"):
        close(apply(np.zeros(3), z, mode), np.zeros(3))
        close(apply([1, 2, 3], z, mode), [1, 2, 3])
    checks.append("zero matrix/zero target identity")
    r = np.diag([10, 9, 1]).astype(np.float32)
    bank = fit(r)
    s, vt, tau, coeff, lam = bank
    close(tau, 19 / 3, 10)
    assert np.count_nonzero(coeff) == 2
    close(apply([0, 0, 1], bank, "B"), [0, 0, 1])
    close(apply([10, 9, 1], bank, "B"), [19 / 3, 19 / 3, 1], 10)
    close(lam, 0.1)
    checks.append("spectrum(10,9,1): tau=19/3, rank=2, tail retained")
    for scale in (1e-8, 1.0, 1e8):
        scaled = fit(r * scale)
        ss, _, tt, _, _ = scaled
        residual = abs(tt - np.maximum(ss.astype(np.float64) - tt, 0).sum())
        assert residual <= 32 * EPS * max(float(ss.sum(dtype=np.float64)), np.finfo(np.float32).tiny)
    checks.append("threshold equation at scales 1e-8,1,1e8")
    for gap in (0.0, 1e-6, 1e-3):
        near = fit(np.diag([1.0, 1.0 - gap, 0.1]))
        close(near[-1], gap)
        close(apply([1, 1, 0], near, "A"), [1 - gap, 1, 0])
    checks.append("A near-tie continuous shrinkage; exact tie identity")
    rank1 = fit(np.array([[4.0, 0, 0]]))
    close(rank1[-1], 0.5)
    close(apply([4, 2, 1], rank1, "A"), apply([4, 2, 1], rank1, "B"), 4)
    close(apply([3, 2, 1], fit(r, gamma=0), "B"), [3, 2, 1])
    equal = fit(np.diag([2, 1, 0]))
    close(equal[2], 1)
    assert equal[3][1] == 0 and equal[3][2] == 0
    checks.append("rank1 A=B=lambda0.5; gamma0 identity; threshold equality coefficient zero")
    d = np.array([10, 9, 1], dtype=np.float32)
    b, mn = apply(d, bank, "B"), apply(d, bank, "B-MN")
    close(np.linalg.norm(b), np.linalg.norm(mn), float(np.linalg.norm(d)))
    close(mn / d, np.full(3, mn[0] / d[0]))
    assert not np.allclose(b, mn)
    checks.append("B-MN same callback norm, original direction, not same vector")
    full = np.stack([apply(row, bank, "B") for row in r])
    local = r.copy()
    local[0] = apply(r[0], bank, "B")
    close(np.linalg.svd(full, compute_uv=False), [19 / 3, 19 / 3, 1], 10)
    close(np.linalg.svd(local, compute_uv=False), [9, 19 / 3, 1], 10)
    objective = lambda x: 0.5 * float(np.sum((x-r).astype(np.float64)**2)) + 0.5 * float(np.linalg.norm(x, 2)**2)
    assert objective(local) > objective(full)
    checks.append("local row edit differs from full proximal map; top direction can change")
    for bad in (np.nan, np.inf):
        try:
            fit([[bad]])
        except ValueError:
            pass
        else:
            raise AssertionError("nonfinite accepted")
    checks.append("nonfinite matrix rejected")
    print(json.dumps({"numpy": np.__version__, "svd_dtype": str(s.dtype), "checks": checks,
                      "passed": len(checks), "tau": tau, "active_rank": int(np.count_nonzero(coeff)),
                      "full_objective": objective(full), "local_objective": objective(local),
                      "tolerance": "rtol=32*eps32, atol=32*eps32*scale; equation uses sum(s) scale"}, indent=2))


if __name__ == "__main__":
    main()
