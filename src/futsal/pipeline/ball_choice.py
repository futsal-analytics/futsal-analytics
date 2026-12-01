"""Which camera's ball to show on each grid frame, chosen over the whole run instead of frame by frame.

The old per-frame rule (a detection beats a prediction, then the nearer camera) has no memory: when the two cameras
disagree it flips between them, so the ball on the map jumps metres back and forth several times a second. Each
camera's tracker also parks on things that are not the ball in play (a spare ball by the touchline, an object behind
a goal), and the per-frame rule shows those whenever the real ball is lost.

Here every frame has three choices (cam1's point, cam2's point, no ball) and one cheapest path through all frames is
found (Viterbi). The path pays
  - per frame: for showing no ball, for a Kalman prediction instead of a detection (more the longer it coasts), for
    a large position sigma, for a point far off the court, and for a point that rests where no ball in play would;
  - per step: for moving faster than a ball does (a smooth robust term plus a hard cost beyond the hardest shot),
    and for changing camera while the two cameras disagree.
Every shown point is one camera's own point: the two are never averaged (an airborne ball's two ground points are on
neither camera's ray), never held over a gap and never moved.

"Rests where no ball in play would": each camera's track is cut into rest episodes (it stays within R_REST of one
spot for at least T_REST_MIN, small holes allowed). An episode that both cameras confirm (both within R_AGREE of the
spot for T_CONFIRM in a row) is a real ball and is never penalised. An unconfirmed one is judged not a ball when
  (a) it rests longer than T_LONG,
  (b) it is more than LINE_TOL outside the lines and rests longer than T_OUT,
  (c) near the lines but not at a corner (corner kicks are taken from the same arc again and again), the same
      camera rests within R_SAME_SPOT of the same spot N_SAME times within T_HORIZON (a parked object sits on the
      same spot to a few cm; other set pieces land in different places),
  (d) near the lines, it is within R_RECUR of an episode judged by (a)-(c) or (e) within T_HORIZON,
  (e) outside the lines, the camera jumped there (> D_FAR) while the other camera kept seeing a ball where it left.
Only the frames of those episodes are penalised: a moving ball crossing a former spot is not touched, and nothing
depends on how long the whole run is beyond T_HORIZON. Every stretch of ball after a hole longer than GAP_MAX_S,
the first one included, pays C_RECONNECT; so a lone one-frame blip is never shown, wherever it is.

What the viewer sees as a jump or a blink: a step of more than about D_REAP_0..D_REAP_1, straight away or across a
hole of at most T_HOLE_S, pays C_REAP on top of the speed terms, so the path no longer hides a far camera change or a
far re-acquisition behind a 1-4 frame hole (the speed limit alone lets 0.2 s cover 7.7 m); it waits for a longer hole
instead, which reads as 'ball lost, ball found'. After the path is chosen, a shown stretch of at most T_BLIP_S between
two holes, with ball shown before and after it, that is more than D_BLIP from the shown ball just before and just
after it is dropped (a blink somewhere else). Points are only removed, never added or moved.

All times are in seconds; the per-frame costs are quoted per 0.1 s and rescaled to `rate`.
"""
import numpy as np

C_NONE = 2.0          # cost of 0.1 s with no ball shown
C_PRED = 0.25         # extra cost per 0.1 s of a Kalman prediction instead of a detection
C_AGE = 0.5           # extra cost per 0.1 s per second since that camera's last detection
C_SIG = 0.3           # cost per 0.1 s per metre of position sigma (prefer the nearer camera)
OFF_FREE = 1.0        # m off the court that costs nothing (ball out of play, small airborne projection)
C_OFF = 1.0           # cost per 0.1 s per metre off the court beyond OFF_FREE
OFF_MAX = 5.0         # m off the court beyond which a point is never shown
V_TYP = 8.0           # m/s, speed scale of the smoothness term
V_MAX = 35.0          # m/s, hardest shot; displacement beyond V_MAX*dt + E0 is implausible
E0 = 0.7              # m, position noise allowed on every step
W_SMOOTH = 0.6        # weight of log(1 + (d / (E0 + V_TYP dt))^2) per step
W_JUMP = 1.0          # cost per metre beyond V_MAX*dt + E0
C_JUMP_MAX = 6.0      # cap of that cost across one or more missing frames (re-acquiring the ball elsewhere)
C_SWITCH = 1.5        # cost of changing camera when the two cameras disagree (scaled down as they agree)
R_AGREE = 1.5         # m, the two cameras see the same ball within this distance
GAP_MAX_S = 3.0       # s, longest hole bridged with the continuity costs; longer holes reconnect freely
C_RECONNECT = 2.0     # cost of re-acquiring the ball after a hole longer than GAP_MAX_S
T_HOLE_S = 0.4        # s, longest hole after which a far re-appearance reads as a jump
D_REAP_0 = 4.0        # m, a step (straight away or across a hole <= T_HOLE_S) costs nothing extra up to here,
D_REAP_1 = 6.0        # m, ... and the full C_REAP from here (linear in between)
C_REAP = 3.0          # cost of such a visible jump
T_BLIP_S = 0.3        # s, a shown stretch this short between two holes ...
D_BLIP = 3.0          # m, ... more than this from the shown ball before and after it is dropped

R_REST = 0.5          # m, a resting point stays within this distance of its episode's mean
T_REST_MIN = 1.0      # s, shortest rest episode
REST_GAP_S = 1.0      # s, longest hole tolerated inside an episode
OUT_TOL_S = 0.3       # s, longest run of stray points tolerated inside an episode
T_CONFIRM = 1.0       # s, two-camera agreement at the spot, in a row, that marks a real ball
T_LINK = 2.0          # s, agreement this close before or after the episode still counts
T_BRIDGE = 0.2        # s, holes in the agreement run that are bridged
T_LONG = 30.0         # s, (a)
LINE_TOL = 0.7        # m, (b) and the band 'near the lines' of (c) (d): LINE_TOL inside the lines and beyond
T_OUT = 5.0           # s, (b)
R_SAME_SPOT = 0.3     # m, (c) the same spot (detection jitter of a still object)
R_CORNER = 1.5        # m, (c) does not apply this close to a court corner (corner kicks)
N_SAME = 3            # (c) episodes at the same spot, this one included
R_RECUR = 1.0         # m, (d)
T_HORIZON = 240.0     # s, (c) (d) how far in time, both ways, other episodes count
D_FAR = 5.0           # m, (e)
T_HANDOVER = 1.5      # s, (e) window before / after the episode
C_STATIC = 6.0        # cost per 0.1 s of a frame of an episode judged not a ball (more than C_NONE)
SIG_NAN = 2.0         # m, sigma assumed where none is given


def _offcourt(p, length, width):
    """metres outside the court lines (negative inside)."""
    return np.maximum(np.maximum(-p[..., 0], p[..., 0] - length), np.maximum(-p[..., 1], p[..., 1] - width))


def _age(f, d, rate):
    """seconds since this camera's last detection (0 at a detection; counts through predictions)."""
    n = len(f)
    last = np.maximum.accumulate(np.where(d & f, np.arange(n), -10**9))
    return np.where(f, (np.arange(n) - last) / rate, np.nan).clip(0, 60)


def _longest_run(mask, bridge):
    """longest run of True; holes of up to `bridge` False frames inside a run are bridged."""
    best = cur = hole = 0
    for m in mask:
        if m:
            cur, hole = cur + 1, 0
            best = max(best, cur)
        else:
            hole += 1
            if hole > bridge:
                cur = 0
    return best


def _rest_runs(p, f, rate):
    """rest episodes of one camera's track: list of (start, end, member frames, mean xy)."""
    n = len(p)
    gap = max(1, round(REST_GAP_S * rate))
    out_tol = round(OUT_TOL_S * rate)
    tmin = T_REST_MIN * rate
    runs, k = [], 0
    while k < n:
        if not f[k]:
            k += 1
            continue
        acc, members, last, nout, j = p[k].copy(), [k], k, 0, k + 1
        while j < n and j - last <= gap:
            if f[j]:
                if np.hypot(*(p[j] - acc / len(members))) <= R_REST:
                    acc += p[j]
                    members.append(j)
                    last, nout = j, 0
                else:
                    nout += 1
                    if nout > out_tol:
                        break
            j += 1
        if last - k + 1 >= tmin:
            runs.append((k, last, np.array(members), acc / len(members)))
            k = last + 1
        else:
            k += 1
    return runs


def _handover(p, f, other, of, s, e, a, rate):
    """(e) the camera jumped to spot `a` (> D_FAR) from where it was just before the episode [s, e] (or jumps away
    just after it), and the other camera, during the episode's first / last T_HANDOVER, sees a ball within reach of
    that place and far from `a`."""
    n = len(p)
    th = max(1, round(T_HANDOVER * rate))
    for before in (True, False):
        if before:
            prev = np.flatnonzero(f[max(0, s - th):s])
            if not len(prev):
                continue
            kq, win = max(0, s - th) + prev[-1], np.arange(s, min(e + 1, s + th + 1))
        else:
            nxt = np.flatnonzero(f[e + 1:min(n, e + th + 1)])
            if not len(nxt):
                continue
            kq, win = e + 1 + nxt[0], np.arange(max(s, e - th), e + 1)
        q = p[kq]
        if np.hypot(*(q - a)) <= D_FAR:
            continue
        ow = win[of[win]]
        if len(ow) and ((np.linalg.norm(other[ow] - q, axis=1) <= E0 + V_TYP * np.abs(ow - kq) / rate)
                        & (np.linalg.norm(other[ow] - a, axis=1) > D_FAR)).any():
            return True
    return False


def rest_penalty(p, f, other, of, rate, length, width, info=None):
    """1.0 on the frames of one camera's rest episodes judged not a ball, else 0 (see the module docstring).
    `other` / `of` are the other camera's points and presence (NaN / False when there is one camera).
    `info`, if a dict, receives the episodes and their verdicts."""
    n = len(p)
    pen = np.zeros(n)
    eps = _rest_runs(p, f, rate) if f.any() else []
    if not eps:
        return pen
    st = np.array([e[0] for e in eps])
    en = np.array([e[1] for e in eps])
    anc = np.array([e[3] for e in eps])
    dur = (en - st + 1) / rate
    oc = _offcourt(anc, length, width)
    corner = np.hypot(np.minimum(np.abs(anc[:, 0]), np.abs(anc[:, 0] - length)),
                      np.minimum(np.abs(anc[:, 1]), np.abs(anc[:, 1] - width))) <= R_CORNER
    link, bridge, hor = round(T_LINK * rate), round(T_BRIDGE * rate), T_HORIZON * rate
    cleared = np.zeros(len(eps), bool)
    for i, (s, e, _, a) in enumerate(eps):
        a0, b0 = max(0, s - link), min(n, e + link + 1)
        both = (f[a0:b0] & of[a0:b0] & (np.linalg.norm(p[a0:b0] - a, axis=1) < R_AGREE)
                & (np.linalg.norm(other[a0:b0] - a, axis=1) < R_AGREE))
        cleared[i] = _longest_run(both, bridge) >= T_CONFIRM * rate
    dist = np.linalg.norm(anc[:, None] - anc[None], axis=2)
    pair = ((st[None] <= en[:, None] + hor) & (en[None] >= st[:, None] - hor)          # within the horizon,
            & ~cleared[None] & ~cleared[:, None]                                          # both unconfirmed,
            & (oc > -LINE_TOL)[None] & (oc > -LINE_TOL)[:, None])                         # both near the lines
    np.fill_diagonal(pair, False)
    rules = {"long": dur > T_LONG,
             "out": (oc > LINE_TOL) & (dur > T_OUT),
             "same": ~corner & ((pair & (dist <= R_SAME_SPOT)).sum(1) >= N_SAME - 1),
             "handover": np.array([oc[i] > 0 and _handover(p, f, other, of, st[i], en[i], anc[i], rate)
                                   for i in range(len(eps))])}
    fixed = ~cleared & np.any(list(rules.values()), axis=0)
    rules["recur"] = ~cleared & ~fixed & (pair & (dist <= R_RECUR) & fixed[None]).any(1)
    bad = fixed | rules["recur"]
    for i in np.flatnonzero(bad):
        pen[eps[i][2]] = 1.0
    pen[f & of & (np.linalg.norm(p - other, axis=1) < R_AGREE)] = 0.0    # a frame the other camera confirms
    if info is not None:
        info.update(start=st, end=en, spot=anc, cleared=cleared, bad=bad, **{k: v & ~cleared for k, v in rules.items()})
    return pen


def choose(per_cam: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], rate: float = 10.0,
           court_length: float = 40.0, court_width: float = 20.0) -> tuple[np.ndarray, np.ndarray]:
    """per_cam {'cam1': (xy (n,2) m, sigma (n,) m, detected (n,) bool), ...} for one or two cameras on a grid of
    `rate` frames per second -> xy (n,2) (NaN = no ball) and the camera number (0 = none): N from a 'camN' key,
    else the key's position + 1."""
    names = list(per_cam)
    C = len(names)
    if not 1 <= C <= 2:
        raise ValueError(f"ball choice takes one or two cameras, got {C}: {names}")
    n = len(per_cam[names[0]][0])
    fdt = 10.0 / rate
    camid = np.array([int(c[3:]) if c.startswith("cam") and c[3:].isdigit() else i + 1 for i, c in enumerate(names)])
    P = np.stack([np.asarray(per_cam[c][0], float).reshape(n, 2) for c in names], 1) if n else np.zeros((0, C, 2))
    fin = np.isfinite(P).all(2)
    two = C == 2
    U = np.full((n, C), np.inf)
    for i, c in enumerate(names):
        _, s, d = per_cam[c]
        p, f, d = P[:, i], fin[:, i], np.asarray(d, bool)
        s = np.clip(np.nan_to_num(np.asarray(s, float), nan=SIG_NAN), 0.0, None)
        ox = np.full(n, np.inf)
        ox[f] = _offcourt(p[f], court_length, court_width)
        u = np.where(d, 0.0, C_PRED + C_AGE * np.nan_to_num(_age(f, d, rate)))
        u = u + C_SIG * s + C_OFF * np.clip(ox - OFF_FREE, 0, None)
        other, of = (P[:, 1 - i], fin[:, 1 - i]) if two else (np.full((n, 2), np.nan), np.zeros(n, bool))
        u = u + C_STATIC * rest_penalty(p, f, other, of, rate, court_length, court_width)
        u[~f | (ox > OFF_MAX)] = np.inf
        U[:, i] = u * fdt
    c_none = C_NONE * fdt
    gap = np.where(fin.all(1), np.linalg.norm(P[:, 0] - P[:, 1], axis=1), np.inf) if two else np.full(n, np.inf)

    G = max(1, round(GAP_MAX_S * rate))
    T = np.full((n, G, C, C), np.inf)     # step cost from (k-g-1, cam a) to (k, cam b) over g frames of no ball
    for g in range(min(G, max(n - 1, 0))):
        dt = (g + 1) / rate
        dd = np.linalg.norm(P[: n - g - 1][:, :, None, :] - P[g + 1:][:, None, :, :], axis=3)
        cost = W_SMOOTH * np.log1p((dd / (E0 + V_TYP * dt)) ** 2)
        jump = W_JUMP * np.clip(dd - (V_MAX * dt + E0), 0, None)
        cost += (np.minimum(jump, C_JUMP_MAX) if g >= 1 else jump) + g * c_none
        if g <= round(T_HOLE_S * rate):
            cost += C_REAP * np.clip((dd - D_REAP_0) / (D_REAP_1 - D_REAP_0), 0, 1)
        if two:
            sw = np.where(np.isfinite(gap[g + 1:]), C_SWITCH * np.clip(gap[g + 1:] / R_AGREE, 0, 1), C_SWITCH)
            cost[:, 0, 1] += sw
            cost[:, 1, 0] += sw
        cost[~np.isfinite(dd)] = np.inf
        T[g + 1:, g] = cost

    best = np.full((n, C), np.inf)
    bp_k = np.full((n, C), -1, np.int64)
    bp_c = np.full((n, C), -1, np.int64)
    lm_val, lm_k, lm_c = np.inf, -1, -1   # min over j <= k-G-1 of best[j, c] - j*c_none (reconnect after long holes)
    ar = np.arange(G)
    for k in range(n):
        if k - G - 1 >= 0:
            jj = k - G - 1
            for a in range(C):
                v = best[jj, a] - jj * c_none
                if v < lm_val:
                    lm_val, lm_k, lm_c = v, jj, a
        if not np.isfinite(U[k]).any():
            continue
        cand_v, cand_k, cand_c = np.full(C, k * c_none + C_RECONNECT), np.full(C, -1), np.full(C, -1)
        if lm_k >= 0:
            v = lm_val + (k - 1) * c_none + C_RECONNECT
            m = v < cand_v
            cand_v[m], cand_k[m], cand_c[m] = v, lm_k, lm_c
        gmax = min(G, k)
        if gmax > 0:
            js = k - 1 - ar[:gmax]
            flat = (best[js][:, :, None] + T[k, :gmax]).reshape(-1, C)
            arg = np.argmin(flat, axis=0)
            v = flat[arg, np.arange(C)]
            m = v < cand_v
            cand_v[m], cand_k[m], cand_c[m] = v[m], js[arg[m] // C], arg[m] % C
        best[k] = U[k] + cand_v
        bp_k[k], bp_c[k] = cand_k, cand_c

    xy, cam = np.full((n, 2), np.nan), np.zeros(n, int)
    endv = best + (n - 1 - np.arange(n))[:, None] * c_none
    if not n or not np.isfinite(endv).any() or endv.min() >= n * c_none:
        return xy, cam
    k, c = np.unravel_index(np.argmin(endv), endv.shape)
    while k >= 0:
        xy[k], cam[k] = P[k, c], camid[c]
        k, c = bp_k[k, c], bp_c[k, c]
    return _drop_blips(xy, cam, rate)


def _drop_blips(xy, cam, rate):
    """drop each shown stretch of at most T_BLIP_S between two holes, with ball shown before and after it, that is
    more than D_BLIP from the shown ball just before and just after it (in place; points are only removed)."""
    fin = np.isfinite(xy).all(1)
    if not fin.any():
        return xy, cam
    edge = np.diff(np.concatenate([[0], fin.astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(edge == 1), np.flatnonzero(edge == -1) - 1
    lmax = max(1, round(T_BLIP_S * rate))
    keep_xy = xy.copy()
    for i in range(1, len(starts) - 1):
        s, e = starts[i], ends[i]
        if e - s + 1 > lmax:
            continue
        dp = np.hypot(*(keep_xy[s] - keep_xy[ends[i - 1]]))
        dn = np.hypot(*(keep_xy[e] - keep_xy[starts[i + 1]]))
        if min(dp, dn) > D_BLIP:
            xy[s:e + 1], cam[s:e + 1] = np.nan, 0
    return xy, cam
