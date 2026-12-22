"""
Local promise checking in a flock: simulation core.

Extends the Adaptive Flock Simulation Algorithm (separation, alignment,
cohesion, goal seeking) with:
  * promises: every agent broadcasts the velocity it intends to have next step
  * three local checks an observer runs on each neighbor
      P1 kept:      did the neighbor move as it announced?
      P2 plausible: does the announcement match the shared rule, recomputed
                    from the part of the neighbor's surroundings the observer sees?
      P3 drift:     is the running mean of the P2 residual persistently off zero?
  * trust per (observer, neighbor) link and exclusion below a threshold
  * attackers, and three baselines (no defense, W-MSR trimming, central monitor)

Everything in the hot loop is compiled with numba.
"""
import numpy as np
from numba import njit

NB = 8  # bins for "how many of the neighbor's neighbors can the observer see"

# defenses
D_NONE, D_LOCAL, D_WMSR, D_CENTRAL = 0, 1, 2, 3
# announcement modes for attackers
ANN_TRUTH, ANN_LIE = 0, 1

# index of entries in the float parameter vector P
(I_DT, I_V0, I_VMAX, I_AMAX, I_RSEP, I_WSEP, I_WALI, I_WCOH, I_WGOAL,
 I_SP, I_SV, I_SA, I_R, I_GAMMA, I_THETA, I_BETA, I_ATT_B, I_Q) = range(18)

N_METRICS = 18
METRIC_NAMES = [
    "exposure_mean", "exposure_end", "t_contain", "false_excl_mean",
    "heading_err_deg", "progress", "astray_frac", "lcc_frac", "mean_degree",
    "bad_links_mean", "exposure_on", "false_excl_end", "contained", "min_dist",
    # added after the first full run (see README): not conditional on the
    # attacker still being a neighbor
    "trusted_links_mean", "influenced_mean", "ever_flagged", "first_flag_time",
]


@njit(cache=True)
def mbin(m):
    if m <= 1:
        return 0
    if m == 2:
        return 1
    if m == 3:
        return 2
    if m == 4:
        return 3
    if m <= 6:
        return 4
    if m <= 9:
        return 5
    if m <= 14:
        return 6
    return 7


@njit(cache=True)
def rule(psx, psy, vsx, vsy, nbp, nbv, use, cnt, ugx, ugy, gw, P):
    """The shared flocking rule. Returns the intended next velocity.

    nbp/nbv: positions and velocities of the cnt agents taken into account.
    use[k]:  1 if agent k counts for alignment and cohesion (separation
             always applies, so excluded agents are still avoided).
    gw:      weight of the goal term (attackers pass their own).
    """
    dt = P[I_DT]
    rs2 = P[I_RSEP] * P[I_RSEP]
    sx = 0.0
    sy = 0.0
    ax = 0.0
    ay = 0.0
    cx = 0.0
    cy = 0.0
    n = 0
    for k in range(cnt):
        dx = psx - nbp[k, 0]
        dy = psy - nbp[k, 1]
        d2 = dx * dx + dy * dy
        if d2 < rs2:
            # separation tapers to zero at r_sep (see README: why)
            d = np.sqrt(d2) if d2 > 0.04 else 0.2
            w = (1.0 / d - 1.0 / P[I_RSEP]) / d
            sx += dx * w
            sy += dy * w
        if use[k] == 1:
            ax += nbv[k, 0]
            ay += nbv[k, 1]
            cx += nbp[k, 0]
            cy += nbp[k, 1]
            n += 1
    fx = P[I_WSEP] * sx + gw * (P[I_V0] * ugx - vsx)
    fy = P[I_WSEP] * sy + gw * (P[I_V0] * ugy - vsy)
    if n > 0:
        fx += P[I_WALI] * (ax / n - vsx) + P[I_WCOH] * (cx / n - psx)
        fy += P[I_WALI] * (ay / n - vsy) + P[I_WCOH] * (cy / n - psy)
    f = np.sqrt(fx * fx + fy * fy)
    if f > P[I_AMAX]:
        fx *= P[I_AMAX] / f
        fy *= P[I_AMAX] / f
    vx = vsx + fx * dt
    vy = vsy + fy * dt
    s = np.sqrt(vx * vx + vy * vy)
    if s > P[I_VMAX]:
        vx *= P[I_VMAX] / s
        vy *= P[I_VMAX] / s
    return vx, vy


@njit(cache=True)
def trimmed_mean(vals, cnt, own, F):
    """W-MSR trimming: drop up to F values above own and up to F below own."""
    if cnt == 0:
        return own, 0
    srt = np.sort(vals[:cnt])
    ng = 0
    nl = 0
    for k in range(cnt):
        if srt[k] > own:
            ng += 1
        elif srt[k] < own:
            nl += 1
    lo = F if F < nl else nl
    hi = F if F < ng else ng
    kept = cnt - lo - hi
    if kept <= 0:
        return own, 0
    s = 0.0
    for k in range(lo, cnt - hi):
        s += srt[k]
    return s / kept, kept


@njit(cache=True)
def rule_wmsr(psx, psy, vsx, vsy, nbp, nbv, cnt, ugx, ugy, gw, P, F, buf):
    dt = P[I_DT]
    rs2 = P[I_RSEP] * P[I_RSEP]
    sx = 0.0
    sy = 0.0
    for k in range(cnt):
        dx = psx - nbp[k, 0]
        dy = psy - nbp[k, 1]
        d2 = dx * dx + dy * dy
        if d2 < rs2:
            d = np.sqrt(d2) if d2 > 0.04 else 0.2
            w = (1.0 / d - 1.0 / P[I_RSEP]) / d
            sx += dx * w
            sy += dy * w
    fx = P[I_WSEP] * sx + gw * (P[I_V0] * ugx - vsx)
    fy = P[I_WSEP] * sy + gw * (P[I_V0] * ugy - vsy)
    for k in range(cnt):
        buf[k] = nbv[k, 0]
    mvx, _ = trimmed_mean(buf, cnt, vsx, F)
    for k in range(cnt):
        buf[k] = nbv[k, 1]
    mvy, _ = trimmed_mean(buf, cnt, vsy, F)
    for k in range(cnt):
        buf[k] = nbp[k, 0]
    mpx, _ = trimmed_mean(buf, cnt, psx, F)
    for k in range(cnt):
        buf[k] = nbp[k, 1]
    mpy, _ = trimmed_mean(buf, cnt, psy, F)
    fx += P[I_WALI] * (mvx - vsx) + P[I_WCOH] * (mpx - psx)
    fy += P[I_WALI] * (mvy - vsy) + P[I_WCOH] * (mpy - psy)
    f = np.sqrt(fx * fx + fy * fy)
    if f > P[I_AMAX]:
        fx *= P[I_AMAX] / f
        fy *= P[I_AMAX] / f
    vx = vsx + fx * dt
    vy = vsy + fy * dt
    s = np.sqrt(vx * vx + vy * vy)
    if s > P[I_VMAX]:
        vx *= P[I_VMAX] / s
        vy *= P[I_VMAX] / s
    return vx, vy


@njit(cache=True)
def simulate(seed, N, T, t_att, P, defense, wmsr_F,
             n_bad, clustered, ann, t_on, t_off,
             eps1, eps2, eps3, ceps1, ceps2, ceps3,
             n_min, n3_min, calibrate, checks_mask):
    """Run one simulation. Returns (metrics, calibration samples...).

    checks_mask: bit 1 = P1, bit 2 = P2, bit 4 = P3 (for ablations).
    """
    np.random.seed(seed)
    dt = P[I_DT]
    R = P[I_R]
    R2 = R * R
    sp = P[I_SP]
    sv = P[I_SV]
    sa = P[I_SA]
    gamma = P[I_GAMMA]
    theta = P[I_THETA]
    beta = P[I_BETA]
    wgoal = P[I_WGOAL]
    att_B = P[I_ATT_B]
    q = P[I_Q]
    ugx, ugy = 1.0, 0.0   # the shared goal direction
    bgx, bgy = 0.0, 1.0   # where attackers want the flock to go

    # --- initial state: a disc with about one agent per unit area
    p = np.zeros((N, 2))
    v = np.zeros((N, 2))
    rad = 0.6 * np.sqrt(N)
    for i in range(N):
        while True:
            x = (2 * np.random.random() - 1) * rad
            y = (2 * np.random.random() - 1) * rad
            if x * x + y * y <= rad * rad:
                break
        p[i, 0] = x
        p[i, 1] = y
        v[i, 0] = P[I_V0] * ugx + 0.05 * np.random.randn()
        v[i, 1] = P[I_V0] * ugy + 0.05 * np.random.randn()

    # --- choose attackers (the same draw for every defense with this seed)
    bad = np.zeros(N, dtype=np.int8)
    perm = np.random.permutation(N)
    if n_bad > 0:
        if clustered == 1:
            c = perm[0]
            d = np.empty(N)
            for i in range(N):
                d[i] = (p[i, 0] - p[c, 0]) ** 2 + (p[i, 1] - p[c, 1]) ** 2
            order = np.argsort(d)
            for k in range(n_bad):
                bad[order[k]] = 1
        else:
            for k in range(n_bad):
                bad[perm[k]] = 1
    # independent stream for the dynamics so attacker choice does not shift it
    np.random.seed(seed + 7919)

    nb = np.zeros((N, N), dtype=np.int32)
    deg = np.zeros(N, dtype=np.int32)
    op = np.zeros((N, N, 2))
    ov = np.zeros((N, N, 2))
    mp = np.zeros((N, 2))
    mv = np.zeros((N, 2))
    pi = np.zeros((N, 2))
    act = np.zeros((N, 2))
    vnew = np.zeros((N, 2))

    A = np.zeros((N, N))
    Bm = np.zeros((N, N))
    nobs = np.zeros((N, N), dtype=np.int32)
    rho = np.zeros((N, N, 2))
    excl = np.zeros((N, N), dtype=np.int8)
    e2 = np.zeros((N, N))
    rx = np.zeros((N, N))
    ry = np.zeros((N, N))
    mb = np.zeros((N, N), dtype=np.int32)

    cA = np.zeros(N)
    cB = np.zeros(N)
    cn = np.zeros(N, dtype=np.int32)
    crho = np.zeros((N, 2))
    gex = np.zeros(N, dtype=np.int8)
    ce2 = np.zeros(N)
    crx = np.zeros(N)
    cry = np.zeros(N)
    cmb = np.zeros(N, dtype=np.int32)
    audited = np.zeros(N, dtype=np.int8)

    tnp = np.zeros((N, 2))
    tnv = np.zeros((N, 2))
    tuse = np.zeros(N, dtype=np.int8)
    buf = np.zeros(N)

    # calibration buffers
    MS = 60000 if calibrate == 1 else 1
    s1 = np.zeros(MS)
    n1 = 0
    s2 = np.zeros((NB, MS))
    n2 = np.zeros(NB, dtype=np.int64)
    s3 = np.zeros((NB, MS))
    n3 = np.zeros(NB, dtype=np.int64)
    c1 = np.zeros(MS)
    nc1 = 0
    c2 = np.zeros((NB, MS))
    nc2 = np.zeros(NB, dtype=np.int64)
    c3 = np.zeros((NB, MS))
    nc3 = np.zeros(NB, dtype=np.int64)

    # metric accumulators
    exp_sum = 0.0
    exp_cnt = 0
    expon_sum = 0.0
    expon_cnt = 0
    fe_sum = 0.0
    fe_cnt = 0
    deg_sum = 0.0
    links_sum = 0.0
    att_steps = 0
    exp_end_sum = 0.0
    exp_end_cnt = 0
    fe_end_sum = 0.0
    fe_end_cnt = 0
    run_low = 0
    t_contain = -1.0
    p_att = np.zeros((N, 2))
    min_dist = 1e9
    tl_sum = 0.0
    infl_sum = 0.0
    # per-step trace: honest-attacker links, trusted ones, and the summed P2
    # error on attacker links and on honest links (with their counts)
    trace = np.zeros((T, 6))
    first_flag = -np.ones(N)

    for t in range(T):
        attacking = False
        if t >= t_att:
            if t_off > 0:
                attacking = ((t - t_att) % (t_on + t_off)) < t_on
            else:
                attacking = True
        if t == t_att:
            for i in range(N):
                p_att[i, 0] = p[i, 0]
                p_att[i, 1] = p[i, 1]

        # ---- who is near whom, and what each agent observes
        for i in range(N):
            deg[i] = 0
        for i in range(N):
            for j in range(i + 1, N):
                dx = p[i, 0] - p[j, 0]
                dy = p[i, 1] - p[j, 1]
                d2 = dx * dx + dy * dy
                if d2 < min_dist and bad[i] == 0 and bad[j] == 0:
                    min_dist = d2
                if d2 < R2:
                    nb[i, deg[i]] = j
                    deg[i] += 1
                    nb[j, deg[j]] = i
                    deg[j] += 1
        for i in range(N):
            for a in range(deg[i]):
                k = nb[i, a]
                op[i, k, 0] = p[k, 0] + sp * np.random.randn()
                op[i, k, 1] = p[k, 1] + sp * np.random.randn()
                ov[i, k, 0] = v[k, 0] + sv * np.random.randn()
                ov[i, k, 1] = v[k, 1] + sv * np.random.randn()
        if defense == D_CENTRAL or calibrate == 1:
            for k in range(N):
                mp[k, 0] = p[k, 0] + sp * np.random.randn()
                mp[k, 1] = p[k, 1] + sp * np.random.randn()
                mv[k, 0] = v[k, 0] + sv * np.random.randn()
                mv[k, 1] = v[k, 1] + sv * np.random.randn()

        # ---- every agent decides and announces
        for i in range(N):
            cnt = deg[i]
            for a in range(cnt):
                k = nb[i, a]
                tnp[a, 0] = op[i, k, 0]
                tnp[a, 1] = op[i, k, 1]
                tnv[a, 0] = ov[i, k, 0]
                tnv[a, 1] = ov[i, k, 1]
                u = 1
                if bad[i] == 0:
                    if defense == D_LOCAL and excl[i, k] == 1:
                        u = 0
                    elif defense == D_CENTRAL and gex[k] == 1:
                        u = 0
                tuse[a] = u
            if bad[i] == 0 and defense == D_WMSR:
                hx, hy = rule_wmsr(p[i, 0], p[i, 1], v[i, 0], v[i, 1], tnp, tnv,
                                   cnt, ugx, ugy, wgoal, P, wmsr_F, buf)
            else:
                hx, hy = rule(p[i, 0], p[i, 1], v[i, 0], v[i, 1], tnp, tnv, tuse,
                              cnt, ugx, ugy, wgoal, P)
            if bad[i] == 1 and attacking:
                # same social forces, but its own goal with weight att_B
                dxv, dyv = rule(p[i, 0], p[i, 1], v[i, 0], v[i, 1], tnp, tnv, tuse,
                                cnt, bgx, bgy, att_B, P)
                act[i, 0] = dxv
                act[i, 1] = dyv
                if ann == ANN_LIE:
                    pi[i, 0] = hx
                    pi[i, 1] = hy
                else:
                    pi[i, 0] = dxv
                    pi[i, 1] = dyv
            else:
                act[i, 0] = hx
                act[i, 1] = hy
                pi[i, 0] = hx
                pi[i, 1] = hy

        # ---- P2 residuals: observers recompute each neighbor's rule output
        if defense == D_LOCAL or calibrate == 1:
            for i in range(N):
                if bad[i] == 1:
                    continue
                for a in range(deg[i]):
                    j = nb[i, a]
                    pjx = op[i, j, 0]
                    pjy = op[i, j, 1]
                    c = 0
                    # the observer itself is one of j's neighbors
                    tnp[c, 0] = p[i, 0]
                    tnp[c, 1] = p[i, 1]
                    tnv[c, 0] = v[i, 0]
                    tnv[c, 1] = v[i, 1]
                    tuse[c] = 1
                    c += 1
                    for b in range(deg[i]):
                        k = nb[i, b]
                        if k == j:
                            continue
                        dx = op[i, k, 0] - pjx
                        dy = op[i, k, 1] - pjy
                        if dx * dx + dy * dy < R2:
                            tnp[c, 0] = op[i, k, 0]
                            tnp[c, 1] = op[i, k, 1]
                            tnv[c, 0] = ov[i, k, 0]
                            tnv[c, 1] = ov[i, k, 1]
                            tuse[c] = 0 if excl[i, k] == 1 else 1
                            c += 1
                    ex, ey = rule(pjx, pjy, ov[i, j, 0], ov[i, j, 1], tnp, tnv,
                                  tuse, c, ugx, ugy, wgoal, P)
                    rx[i, j] = pi[j, 0] - ex
                    ry[i, j] = pi[j, 1] - ey
                    e2[i, j] = np.sqrt(rx[i, j] ** 2 + ry[i, j] ** 2)
                    mb[i, j] = mbin(c)
        if defense == D_CENTRAL or calibrate == 1:
            for j in range(N):
                audited[j] = 1 if np.random.random() < q else 0
                c = 0
                for k in range(N):
                    if k == j:
                        continue
                    dx = mp[k, 0] - mp[j, 0]
                    dy = mp[k, 1] - mp[j, 1]
                    if dx * dx + dy * dy < R2:
                        tnp[c, 0] = mp[k, 0]
                        tnp[c, 1] = mp[k, 1]
                        tnv[c, 0] = mv[k, 0]
                        tnv[c, 1] = mv[k, 1]
                        tuse[c] = 0 if gex[k] == 1 else 1
                        c += 1
                ex, ey = rule(mp[j, 0], mp[j, 1], mv[j, 0], mv[j, 1], tnp, tnv,
                              tuse, c, ugx, ugy, wgoal, P)
                crx[j] = pi[j, 0] - ex
                cry[j] = pi[j, 1] - ey
                ce2[j] = np.sqrt(crx[j] ** 2 + cry[j] ** 2)
                cmb[j] = mbin(c)

        # ---- move
        for i in range(N):
            vnew[i, 0] = act[i, 0] + sa * np.random.randn()
            vnew[i, 1] = act[i, 1] + sa * np.random.randn()
        for i in range(N):
            v[i, 0] = vnew[i, 0]
            v[i, 1] = vnew[i, 1]
            p[i, 0] += v[i, 0] * dt
            p[i, 1] += v[i, 1] * dt

        # ---- P1, P3, trust update and exclusion (local)
        if defense == D_LOCAL or calibrate == 1:
            for i in range(N):
                if bad[i] == 1:
                    continue
                for a in range(deg[i]):
                    j = nb[i, a]
                    ox = v[j, 0] + sv * np.random.randn()
                    oy = v[j, 1] + sv * np.random.randn()
                    e1 = np.sqrt((ox - pi[j, 0]) ** 2 + (oy - pi[j, 1]) ** 2)
                    rho[i, j, 0] = (1 - beta) * rho[i, j, 0] + beta * rx[i, j]
                    rho[i, j, 1] = (1 - beta) * rho[i, j, 1] + beta * ry[i, j]
                    nobs[i, j] += 1
                    e3 = np.sqrt(rho[i, j, 0] ** 2 + rho[i, j, 1] ** 2)
                    b = mb[i, j]
                    if calibrate == 1:
                        if t >= 100 and np.random.random() < 0.03:
                            if n1 < MS:
                                s1[n1] = e1
                                n1 += 1
                            if n2[b] < MS:
                                s2[b, n2[b]] = e2[i, j]
                                n2[b] += 1
                            if nobs[i, j] >= n3_min and n3[b] < MS:
                                s3[b, n3[b]] = e3
                                n3[b] += 1
                    if defense == D_LOCAL:
                        broken = 0
                        if (checks_mask & 1) and e1 > eps1:
                            broken = 1
                        if (checks_mask & 2) and e2[i, j] > eps2[b]:
                            broken = 1
                        if (checks_mask & 4) and nobs[i, j] >= n3_min and e3 > eps3[b]:
                            broken = 1
                        A[i, j] = gamma * A[i, j] + (1 - broken)
                        Bm[i, j] = gamma * Bm[i, j] + broken
                        if nobs[i, j] >= n_min:
                            tr = (A[i, j] + 1.0) / (A[i, j] + Bm[i, j] + 2.0)
                            excl[i, j] = 1 if tr < theta else 0
        # ---- the same checks run by a central monitor that sees everyone
        if defense == D_CENTRAL or calibrate == 1:
            for j in range(N):
                if audited[j] == 0:
                    continue
                ox = v[j, 0] + sv * np.random.randn()
                oy = v[j, 1] + sv * np.random.randn()
                e1 = np.sqrt((ox - pi[j, 0]) ** 2 + (oy - pi[j, 1]) ** 2)
                crho[j, 0] = (1 - beta) * crho[j, 0] + beta * crx[j]
                crho[j, 1] = (1 - beta) * crho[j, 1] + beta * cry[j]
                cn[j] += 1
                e3 = np.sqrt(crho[j, 0] ** 2 + crho[j, 1] ** 2)
                b = cmb[j]
                if calibrate == 1:
                    if t >= 100 and np.random.random() < 0.3:
                        if nc1 < MS:
                            c1[nc1] = e1
                            nc1 += 1
                        if nc2[b] < MS:
                            c2[b, nc2[b]] = ce2[j]
                            nc2[b] += 1
                        if cn[j] >= n3_min and nc3[b] < MS:
                            c3[b, nc3[b]] = e3
                            nc3[b] += 1
                if defense == D_CENTRAL:
                    broken = 0
                    if (checks_mask & 1) and e1 > ceps1:
                        broken = 1
                    if (checks_mask & 2) and ce2[j] > ceps2[b]:
                        broken = 1
                    if (checks_mask & 4) and cn[j] >= n3_min and e3 > ceps3[b]:
                        broken = 1
                    cA[j] = gamma * cA[j] + (1 - broken)
                    cB[j] = gamma * cB[j] + broken
                    if cn[j] >= n_min:
                        tr = (cA[j] + 1.0) / (cA[j] + cB[j] + 2.0)
                        gex[j] = 1 if tr < theta else 0

        # ---- metrics
        if t >= t_att:
            att_steps += 1
            hb = 0
            hb_tr = 0
            hh = 0
            hh_ex = 0
            dsum = 0
            infl = 0
            for i in range(N):
                dsum += deg[i]
                if bad[i] == 1:
                    continue
                under = 0
                for a in range(deg[i]):
                    j = nb[i, a]
                    if defense == D_LOCAL:
                        ex_ij = excl[i, j]
                    elif defense == D_CENTRAL:
                        ex_ij = gex[j]
                    else:
                        ex_ij = 0
                    if bad[j] == 1:
                        hb += 1
                        if defense == D_LOCAL:
                            trace[t, 2] += e2[i, j]
                            trace[t, 3] += 1
                        if ex_ij == 0:
                            hb_tr += 1
                            under = 1
                        elif first_flag[j] < 0:
                            first_flag[j] = (t - t_att) * dt
                    else:
                        if defense == D_LOCAL:
                            trace[t, 4] += e2[i, j]
                            trace[t, 5] += 1
                        hh += 1
                        if ex_ij == 1:
                            hh_ex += 1
                infl += under
            trace[t, 0] = hb
            trace[t, 1] = hb_tr
            deg_sum += dsum / N
            links_sum += hb
            tl_sum += hb_tr
            infl_sum += infl
            if hb > 0:
                e = hb_tr / hb
                exp_sum += e
                exp_cnt += 1
                if attacking:
                    expon_sum += e
                    expon_cnt += 1
                if t >= T - 100:
                    exp_end_sum += e
                    exp_end_cnt += 1
                if e <= 0.1:
                    run_low += 1
                    if run_low >= 20 and t_contain < 0:
                        t_contain = (t - 19 - t_att) * dt
                else:
                    run_low = 0
            if hh > 0:
                fe_sum += hh_ex / hh
                fe_cnt += 1
                if t >= T - 100:
                    fe_end_sum += hh_ex / hh
                    fe_end_cnt += 1

    # ---- end-of-run outcome for honest agents
    nh = 0
    cx = 0.0
    cy = 0.0
    astray = 0
    for i in range(N):
        if bad[i] == 1:
            continue
        nh += 1
        dx = p[i, 0] - p_att[i, 0]
        dy = p[i, 1] - p_att[i, 1]
        cx += dx
        cy += dy
        ang = np.abs(np.arctan2(dy * ugx - dx * ugy, dx * ugx + dy * ugy))
        if ang > np.pi / 4:
            astray += 1
    cx /= nh
    cy /= nh
    heading = np.abs(np.arctan2(cy * ugx - cx * ugy, cx * ugx + cy * ugy)) * 180 / np.pi
    progress = (cx * ugx + cy * ugy) / (P[I_V0] * (T - t_att) * dt)

    # largest connected group of honest agents at the end
    comp = -np.ones(N, dtype=np.int32)
    best = 0
    stack = np.zeros(N, dtype=np.int32)
    for i in range(N):
        if bad[i] == 1 or comp[i] >= 0:
            continue
        size = 0
        top = 0
        stack[0] = i
        comp[i] = i
        top = 1
        while top > 0:
            top -= 1
            a = stack[top]
            size += 1
            for j in range(N):
                if bad[j] == 1 or comp[j] >= 0:
                    continue
                dx = p[a, 0] - p[j, 0]
                dy = p[a, 1] - p[j, 1]
                if dx * dx + dy * dy < R2:
                    comp[j] = i
                    stack[top] = j
                    top += 1
        if size > best:
            best = size

    m = np.zeros(N_METRICS)
    m[0] = exp_sum / exp_cnt if exp_cnt > 0 else np.nan
    m[1] = exp_end_sum / exp_end_cnt if exp_end_cnt > 0 else np.nan
    m[2] = t_contain
    m[3] = fe_sum / fe_cnt if fe_cnt > 0 else np.nan
    m[4] = heading
    m[5] = progress
    m[6] = astray / nh
    m[7] = best / nh
    m[8] = deg_sum / att_steps if att_steps > 0 else np.nan
    m[9] = links_sum / att_steps if att_steps > 0 else np.nan
    m[10] = expon_sum / expon_cnt if expon_cnt > 0 else np.nan
    m[11] = fe_end_sum / fe_end_cnt if fe_end_cnt > 0 else np.nan
    m[12] = 1.0 if t_contain >= 0 else 0.0
    m[13] = np.sqrt(min_dist)
    m[14] = tl_sum / att_steps if att_steps > 0 else np.nan
    m[15] = infl_sum / att_steps if att_steps > 0 else np.nan
    nbad = 0
    nfl = 0
    ft = 0.0
    for j in range(N):
        if bad[j] == 1:
            nbad += 1
            if first_flag[j] >= 0:
                nfl += 1
                ft += first_flag[j]
    m[16] = nfl / nbad if nbad > 0 else np.nan
    m[17] = ft / nfl if nfl > 0 else np.nan
    return m, s1[:n1], s2, n2, s3, n3, c1[:nc1], c2, nc2, c3, nc3, trace


def default_params(R=2.0):
    P = np.zeros(18)
    P[I_DT] = 0.1
    P[I_V0] = 1.0
    P[I_VMAX] = 1.5
    P[I_AMAX] = 2.0
    P[I_RSEP] = 1.0
    P[I_WSEP] = 1.0
    P[I_WALI] = 1.0
    P[I_WCOH] = 0.5
    P[I_WGOAL] = 0.1
    P[I_SP] = 0.02
    P[I_SV] = 0.02
    P[I_SA] = 0.01
    P[I_R] = R
    P[I_GAMMA] = 0.95
    P[I_THETA] = 0.7
    P[I_BETA] = 0.05
    P[I_ATT_B] = 2.0
    P[I_Q] = 1.0
    return P


INF8 = np.full(NB, np.inf)


def run(seed, R=2.0, defense=D_NONE, wmsr_F=1, n_bad=0, clustered=0,
        ann=ANN_TRUTH, att_B=2.0, t_on=0, t_off=0, thr=None, q=1.0,
        N=100, T=700, t_att=150, calibrate=0, checks_mask=7, theta=None,
        overrides=None):
    P = default_params(R)
    P[I_ATT_B] = att_B
    P[I_Q] = q
    if theta is not None:
        P[I_THETA] = theta
    if overrides:
        for k, val in overrides.items():
            P[k] = val
    if thr is None:
        e1, e2, e3, c1, c2, c3 = np.inf, INF8, INF8, np.inf, INF8, INF8
    else:
        e1, e2, e3 = thr["eps1"], np.asarray(thr["eps2"]), np.asarray(thr["eps3"])
        c1, c2, c3 = thr["ceps1"], np.asarray(thr["ceps2"]), np.asarray(thr["ceps3"])
    return simulate(seed, N, T, t_att, P, defense, wmsr_F, n_bad, clustered,
                    ann, t_on, t_off, e1, e2, e3, c1, c2, c3, 10, 40,
                    calibrate, checks_mask)
