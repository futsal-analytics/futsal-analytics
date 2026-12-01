"""Guards around the closed-set linker (pipeline.link_closed): who may hold a player slot, and ReID checks on what
the slots end up holding.

The closed set gives every long, clean tracklet a slot when one is free, and the team is read from the bib (team B =
"no bib"). Four things went wrong on a full match (10:00-24:00 of the 2026-11-03 game) and are handled here:

  parked people      a coach, a substitute or a referee standing just outside a touchline is a perfect long team-B
                     tracklet, takes a B slot and pushes a real player out (drop_parked).
  bib flips          a player who takes the bib off (or whose bib is misread for a while) continues as a tracklet of
                     the other team, which the team rule keeps out of his own slot. A tracklet joined to a confident
                     tracklet of the other team by tight, mutual-best, ReID-consistent hand-overs may also take that
                     team's slots, at a per-sample penalty (allowed_teams).
  ReID breaks        the motion links alone let a slot jump to a different person across a gap; a hand-over whose
                     two ends clearly look like different people is forbidden in one slot (reid_veto).
  wrong person       the cross-team slots can still end up holding someone of the other team (a goalkeeper, who
                     wears no bib). On the chained identities of the whole match, every source piece whose box team
                     labels disagree with its identity's team is compared by ReID with every identity and removed,
                     moved or filled where ReID clearly says so (post_checks).

ReID here is the mean of the boxes' own embeddings (cams[c].reid), per camera: the two phones see different sides of
a player, so a same-camera comparison is used whenever both sides have one. Only boxes >= 40 px high with
confidence >= 0.4 count (a far-side 30 px crop is mostly background).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import TYPE_CHECKING

import numpy as np

from ..court import Court
from .boxes import CamBoxes, Track
from .identity import team_vote

if TYPE_CHECKING:                                                   # link_closed imports this module
    from .link_closed import ClosedParams

REID_MIN_H = 40.0                 # px: smaller boxes give no usable embedding or shirt colour
REID_MIN_CONF = 0.4
PROTO_S = 60.0                    # post checks: identity prototypes from the 60 s before / after a piece ...
PROTO_SKIP_S = 5.0                # ... leaving out the 5 s next to it (the junction may itself be wrong)
STOPPAGE_TAIL_S = 10.0            # a piece starting up to 10 s after a stoppage still uses the stoppage's prototypes
PIECE_S = 6.0                     # a piece is described by the ReID of its first 6 s


# ---------------------------------------------------------------------------------------------------------------
# People parked off the pitch
# ---------------------------------------------------------------------------------------------------------------

def off_pitch_band(xy: np.ndarray, court: Court, band: float, goal_out: float) -> np.ndarray:
    """bool per point: within `band` m inside a touchline or beyond it, or more than `goal_out` m behind a goal line.
    Goalkeepers (inside the pitch near the goal line) are never in it."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    return (xy[:, 1] < band) | (xy[:, 1] > court.width - band) | (xy[:, 0] < -goal_out) | \
        (xy[:, 0] > court.length + goal_out)


def parked_mask(ks: np.ndarray, xy: np.ndarray, court: Court, band: float = 0.75, goal_out: float = 0.5,
                r: float = 1.0, hold_s: float = 30.0, frac: float = 0.5, rate: float = 10.0,
                cell: float = 0.25) -> np.ndarray:
    """ks (n,) grid frames and xy (n, 2) metres of every tracklet point of a clip -> bool (n,): the point is in the
    off-pitch band (off_pitch_band) and band points of anyone lay within r m of it in >= frac of the frames of the
    hold_s seconds before it or of the hold_s seconds after it. One-sided windows, so the first and last seconds of
    a stay count too; occupancy is counted over everyone, so a bench where people take turns is still a bench. A
    kick-in (a few seconds on the line) never fills hold_s."""
    ks = np.asarray(ks, int)
    xy = np.asarray(xy, float).reshape(-1, 2)
    out = np.zeros(len(ks), bool)
    if not len(ks) or hold_s <= 0:
        return out
    z = np.isfinite(xy).all(1) & off_pitch_band(xy, court, band, goal_out)
    if not z.any():
        return out
    from scipy import ndimage
    zi = np.flatnonzero(z)
    lo, hi = int(ks[zi].min()), int(ks[zi].max())
    x0, y0 = float(xy[zi, 0].min()) - r, float(xy[zi, 1].min()) - r
    gx = ((xy[zi, 0] - x0) / cell).astype(int)
    gy = ((xy[zi, 1] - y0) / cell).astype(int)
    rr = int(np.ceil(r / cell))
    nx, ny = int(gx.max()) + rr + 1, int(gy.max()) + rr + 1
    occ = np.zeros((hi - lo + 1, ny, nx), bool)                     # (frame, cell) occupied by a band point
    occ[ks[zi] - lo, gy, gx] = True
    yy, xx = np.mgrid[-rr:rr + 1, -rr:rr + 1]
    disc = (yy ** 2 + xx ** 2) * cell * cell <= r * r
    dil = ndimage.binary_dilation(occ, structure=disc[None])        # ... or within r of one
    cells, inv = np.unique(np.stack([gy, gx], 1), axis=0, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    D = dil[:, cells[:, 0], cells[:, 1]].astype(np.int32)           # (frames, cells that hold a point)
    cs = np.vstack([np.zeros((1, len(cells)), np.int32), np.cumsum(D, 0)])
    H = int(round(hold_s * rate))
    f = ks[zi] - lo
    n = hi - lo + 1
    past = cs[f + 1, inv] - cs[np.maximum(f - H, 0), inv]
    fut = cs[np.minimum(f + H + 1, n), inv] - cs[f, inv]
    out[zi] = (past >= frac * (H + 1)) | (fut >= frac * (H + 1))
    return out


def drop_parked(T: list[Track], P: ClosedParams, court: Court, rate: float) -> tuple[list[Track], int]:
    """(tracklets without their parked points, points dropped). Parked points are parked_mask over all points of T,
    except those whose own tracklet moves faster than park_slow m/s over +-1 s (a player running past the bench
    keeps his points). Tracklets are split where points were dropped; tracklets left empty disappear."""
    ks, xy, own = [], [], []
    for i, t in enumerate(T):
        for k, pt in t.items():
            ks.append(k)
            xy.append(pt.xy)
            own.append(i)
    if not ks or P.park_hold_s <= 0:
        return T, 0
    m = parked_mask(np.array(ks), np.array(xy), court, P.park_band, P.park_goal_out, P.park_r, P.park_hold_s,
                    P.park_frac, rate)
    if P.park_slow > 0:
        step = int(rate)
        for q in np.flatnonzero(m):
            t = T[own[q]]
            k = ks[q]
            near = [kk for kk in (k - step, k + step) if kk in t]
            if len(near) == 2 and np.linalg.norm(t[near[1]].xy - t[near[0]].xy) / (2 * step / rate) > P.park_slow:
                m[q] = False
    if not m.any():
        return T, 0
    drop: dict[int, set[int]] = {}
    for q in np.flatnonzero(m):
        drop.setdefault(own[q], set()).add(ks[q])
    out = []
    for i, t in enumerate(T):
        if i not in drop:
            out.append(t)
            continue
        cur: Track = {}
        for k in sorted(t):
            if k in drop[i]:
                if cur:
                    out.append(cur)
                cur = {}
            else:
                cur[k] = t[k]
        if cur:
            out.append(cur)
    return out, int(m.sum())


# ---------------------------------------------------------------------------------------------------------------
# ReID of track pieces
# ---------------------------------------------------------------------------------------------------------------

def side_embedding(cams: dict[str, CamBoxes], tr: Track, ks, min_boxes: int = 3) -> dict:
    """{camera: mean unit ReID of the track's good boxes (>= REID_MIN_H px, conf >= REID_MIN_CONF) at frames ks of
    that camera, '*': pooled over both}, each only with >= min_boxes boxes. Empty without ReID."""
    acc: dict[str, list[np.ndarray]] = defaultdict(list)
    for k in ks:
        p = tr.get(k)
        if p is None:
            continue
        for c, i in p.boxes:
            cb = cams[c]
            if cb.reid is None or cb.h[i] < REID_MIN_H or cb.conf[i] < REID_MIN_CONF:
                continue
            v = cb.reid[i]
            n = float(np.linalg.norm(v))
            if n > 0.5:                                             # zero rows: boxes without an embedding
                acc[c].append(v / n)
    out = {}
    for c, L in acc.items():
        if len(L) >= min_boxes:
            m = np.mean(L, 0)
            out[c] = m / np.linalg.norm(m)
    allv = [e for L in acc.values() for e in L]
    if len(allv) >= min_boxes:
        m = np.mean(allv, 0)
        out["*"] = m / np.linalg.norm(m)
    return out


def reid_sim(a: dict, b: dict, same_only: bool = False) -> float | None:
    """Cosine of two side_embedding results: the mean over the cameras both have, else (unless same_only) the pooled
    vectors; None when there is nothing to compare."""
    sh = [c for c in a if c != "*" and c in b]
    if sh:
        return float(np.mean([a[c] @ b[c] for c in sh]))
    if not same_only and "*" in a and "*" in b:
        return float(a["*"] @ b["*"])
    return None


def end_embeddings(tl, cams: dict[str, CamBoxes], P: ClosedParams, rate: float, cache: dict) -> tuple[dict, dict]:
    """(head, tail) side embeddings of a link_closed._Tl: its first / last reid_end_s seconds of points."""
    key = id(tl)
    if key not in cache:
        w = int(round(P.reid_end_s * rate))
        cache[key] = (side_embedding(cams, tl.tr, [int(k) for k in tl.ks[:w]], P.reid_min_boxes),
                      side_embedding(cams, tl.tr, [int(k) for k in tl.ks[-w:]], P.reid_min_boxes))
    return cache[key]


def reid_veto(A, B, cams: dict[str, CamBoxes], P: ClosedParams, rate: float, cache: dict) -> bool:
    """True when the hand-over A -> B (A ends before B starts) must not be inside one slot: its same-camera ReID
    cosine (reid_end_s next to the junction on each side) is < reid_veto_cos, and the hand-over is not a tight one
    (gap > reid_veto_gap_s) or one side is short (< reid_veto_short_s). Short pieces and gaps are exactly where the
    motion reward cannot tell two people apart, and where a goal-mouth or touchline scramble swaps them; a tight
    hand-over of two long tracklets is left to the motion terms (a turned body changes the crop a lot)."""
    if P.reid_veto_cos is None:
        return False
    gap = B.start - A.end
    if not (gap > P.reid_veto_gap_s * rate or len(A) < P.reid_veto_short_s * rate or
            len(B) < P.reid_veto_short_s * rate):
        return False
    cs = reid_sim(end_embeddings(A, cams, P, rate, cache)[1], end_embeddings(B, cams, P, rate, cache)[0],
                  same_only=True)
    return cs is not None and cs < P.reid_veto_cos


# ---------------------------------------------------------------------------------------------------------------
# Bib flips: which teams' slots a tracklet may take
# ---------------------------------------------------------------------------------------------------------------

def keeper_like(tl, court: Court, P: ClosedParams) -> bool:
    """The tracklet's median position is within keeper_x_m of a goal line (or behind it) and keeper_y[0] <= y <=
    keeper_y[1]: where a goalkeeper stands. Keepers wear no bib, so their team label says nothing about their team."""
    xy = np.stack([tl.tr[int(k)].xy for k in tl.ks])
    mx, my = float(np.median(xy[:, 0])), float(np.median(xy[:, 1]))
    y0, y1 = P.keeper_y
    return (mx < P.keeper_x_m or mx > court.length - P.keeper_x_m) and y0 <= my <= y1


def allowed_teams(tls: list, ctx, P: ClosedParams, cache: dict) -> tuple[list[set[str]], int]:
    """(teams whose slots each tracklet may take, how many decided tracklets got both). 'U' tracklets: both. A
    decided tracklet ('A' / 'B') may also take the other team's slots when tight hand-overs join it to an ANCHOR of
    the other team: a tracklet of that team >= anchor_min_s long whose box-height-weighted A share is confident
    (>= anchor_share, or <= 1 - anchor_share).

    A tight hand-over a -> b: b starts <= flip_gap_s after a ends, <= flip_m from a's end, reachable, and each is
    the other's best such partner (smallest gap, then distance). The links are walked up to cross_depth steps (None:
    the whole chain), but never through a link whose ReID cosine is known and < cross_cos, and never from a
    keeper-like tracklet (keeper_like). Why: a bib taken off or misread for a while is the same person a few tenths
    of a second and less than a metre away, while a whole chain without the ReID gate pulled the goalkeeper of one
    team into the other team's slots."""
    rate = ctx.rate
    gap = max(1, int(round(P.flip_gap_s * rate)))
    order = sorted(range(len(tls)), key=lambda t: tls[t].start)
    starts = np.array([tls[t].start for t in order])
    best_out: dict[int, tuple] = {}
    best_in: dict[int, tuple] = {}
    for a in range(len(tls)):
        A = tls[a]
        lo, hi = np.searchsorted(starts, A.end + 1), np.searchsorted(starts, A.end + gap + 1)
        pa = A.tr[A.end].xy
        for b in (order[q] for q in range(lo, hi)):
            B = tls[b]
            d = float(np.linalg.norm(B.tr[B.start].xy - pa))
            if d > P.flip_m or not ctx.reach({A.end: A.tr[A.end]}, {B.start: B.tr[B.start]}, P):
                continue
            key = (B.start - A.end, d)
            if a not in best_out or key < best_out[a][0]:
                best_out[a] = (key, b)
            if b not in best_in or key < best_in[b][0]:
                best_in[b] = (key, a)
    adj: dict[int, list[int]] = defaultdict(list)
    for a, (_, b) in best_out.items():
        if best_in.get(b, (None, None))[1] != a:                   # not mutual
            continue
        if P.cross_cos is not None:
            cs = reid_sim(end_embeddings(tls[a], ctx.cams, P, rate, cache)[1],
                          end_embeddings(tls[b], ctx.cams, P, rate, cache)[0])
            if cs is not None and cs < P.cross_cos:
                continue
        adj[a].append(b)
        adj[b].append(a)
    anchor = {}
    for n, N in enumerate(tls):
        if N.team not in ("A", "B") or n not in adj or len(N) < P.anchor_min_s * rate:
            continue
        s = team_vote(N.tr, ctx.cams, camera_conflict=P.team_camera_conflict)[1]
        if np.isfinite(s) and (s >= P.anchor_share or s <= 1 - P.anchor_share):
            anchor[n] = N.team
    keep_c: dict[int, bool] = {}

    def keeper(n: int) -> bool:
        if n not in keep_c:
            keep_c[n] = keeper_like(tls[n], ctx.court, P)
        return keep_c[n]
    allowed, n_cross = [], 0
    for t, tl in enumerate(tls):
        if tl.team not in ("A", "B"):
            allowed.append({"A", "B"})
            continue
        other = "B" if tl.team == "A" else "A"
        ok = False
        if t in adj and not keeper(t):                              # breadth-first walk over the tight links
            seen, front, dd = {t}, [t], 0
            while front and not ok and (P.cross_depth is None or dd < P.cross_depth):
                dd += 1
                nxt = []
                for u in front:
                    for v in adj[u]:
                        if v in seen:
                            continue
                        seen.add(v)
                        if anchor.get(v) == other:
                            ok = True
                            break
                        nxt.append(v)
                    if ok:
                        break
                front = nxt
        if ok:
            n_cross += 1
            allowed.append({"A", "B"})
        else:
            allowed.append({tl.team})
    return allowed, n_cross


# ---------------------------------------------------------------------------------------------------------------
# Match-level ReID checks on the chained identities
# ---------------------------------------------------------------------------------------------------------------

def box_team_share(cams: dict[str, CamBoxes], tr: Track, ks) -> tuple[float, int]:
    """(share of 'A' among the good, team-labelled boxes of track tr at frames ks, number of such boxes)."""
    a = n = 0
    for k in ks:
        for c, i in tr[k].boxes:
            cb = cams[c]
            t = cb.team[i]
            if cb.h[i] >= REID_MIN_H and cb.conf[i] >= REID_MIN_CONF and t in ("A", "B"):
                n += 1
                a += t == "A"
    return (a / n if n else np.nan), n


def _box_owner(tracklets: list[Track]) -> dict[tuple, int]:
    box2tl = {}
    for ti, t in enumerate(tracklets):
        for p in t.values():
            for b in p.boxes:
                box2tl[tuple(b)] = ti
    return box2tl


def source_runs(tr: Track, box2tl: dict[tuple, int]) -> list[tuple[list[int], int]]:
    """[(frames, source tracklet)]: runs of an identity's box points by the input tracklet most of their boxes come
    from (box-less filled points are skipped). A run is one piece the linker took as a whole."""
    ks, src = [], []
    for k in sorted(tr):
        bx = tr[k].boxes
        if not bx:
            continue
        c = Counter(box2tl.get(tuple(b), -1) for b in bx).most_common(1)[0][0]
        if c < 0:
            continue
        ks.append(k)
        src.append(c)
    out, s = [], 0
    for i in range(1, len(ks) + 1):
        if i == len(ks) or src[i] != src[i - 1]:
            out.append((ks[s:i], src[s]))
            s = i
    return out


def cut_points(tr: Track, kk) -> set[int]:
    """Remove frames kk and the box-less (gap-filled) points next to them from tr in place; returns the removed frames.
    A fill between a removed piece and the rest of the identity was drawn towards the wrong person."""
    kset = set(kk)
    allk = sorted(tr)
    rm = set(kk)
    for j, k in enumerate(allk):
        if k in kset:
            for step in (-1, 1):
                m = j + step
                while 0 <= m < len(allk) and not tr[allk[m]].boxes:
                    rm.add(allk[m])
                    m += step
    for k in rm:
        tr.pop(k, None)
    return rm


class _Protos:
    """Identity prototypes for the post checks: side_embedding of every other point of identity q in a frame range,
    from the PROTO_S seconds before and after a piece (PROTO_SKIP_S next to it left out). A piece that starts in a
    stoppage (P.post_stoppage_s, plus STOPPAGE_TAIL_S) takes the clean minute before and after the stoppage instead:
    during a stoppage people stand mixed, bibs come off and the slots themselves are least reliable. Only identities
    with >= post_min_pts points are candidates (a fragment has no stable look)."""

    def __init__(self, ids: list[Track], cams: dict[str, CamBoxes], P: ClosedParams, rate: float):
        self.ids, self.cams, self.P = ids, cams, P
        self.big = [q for q, tr in enumerate(ids) if len(tr) >= P.post_min_pts]
        self.n = int(round(PROTO_S * rate))
        self.skip = int(round(PROTO_SKIP_S * rate))
        self.tail = int(round(STOPPAGE_TAIL_S * rate))
        st = P.post_stoppage_s
        self.stop = None if st is None else (int(round(st[0] * rate)), int(round(st[1] * rate)))
        self.cache: dict[tuple, dict] = {}

    def proto(self, q: int, lo: int, hi: int) -> dict:
        key = (q, lo, hi)
        if key not in self.cache:
            tr = self.ids[q]
            self.cache[key] = side_embedding(self.cams, tr, [k for k in range(max(0, lo), hi, 2) if k in tr],
                                             self.P.reid_min_boxes)
        return self.cache[key]

    def ranges(self, k0: int, k1: int) -> list[tuple[int, int]]:
        if self.stop is not None and self.stop[0] - self.n <= k0 < self.stop[1] + self.tail:
            return [(self.stop[0] - self.n, self.stop[0]), (self.stop[1], self.stop[1] + self.n)]
        return [(k0 - self.n, k0 - self.skip), (k1 + self.skip, k1 + self.n)]

    def ranking(self, e: dict, k0: int, k1: int) -> dict[int, float]:
        """{identity: best cosine of e to its prototypes around k0..k1} over the big identities that have one."""
        res = {}
        for r in self.big:
            v = [reid_sim(self.proto(r, a, b), e) for a, b in self.ranges(k0, k1)]
            v = [x for x in v if x is not None]
            if v:
                res[r] = max(v)
        return res


def post_check(ids: list[Track], teams: list[str], tracklets: list[Track], cams: dict[str, CamBoxes],
               P: ClosedParams, rate: float) -> int:
    """Remove wrong-team pieces: every source piece (source_runs) of an identity whose box team labels disagree with
    the identity's team (A share <= 0.3 in an A identity, >= 0.7 in a B one, >= 5 labelled good boxes) is compared
    by ReID (its first PIECE_S) with every big identity (_Protos). It is removed, with its box-less filled
    neighbours, when another identity beats its own by >= post_margin (or its own has no prototype there). Why: the
    cross-team slots exist for bib flips, but a person of the other team (above all a goalkeeper without a bib) can
    slip into one; the label disagreement says where to look and ReID decides. Returns pieces removed."""
    box2tl = _box_owner(tracklets)
    pr = _Protos(ids, cams, P, rate)
    n_piece = int(round(PIECE_S * rate))
    drops = []
    for q, tr in enumerate(ids):
        tm = teams[q]
        if tm not in ("A", "B"):
            continue
        for kk, _ in source_runs(tr, box2tl):
            sh, n = box_team_share(cams, tr, kk)
            if n < 5 or np.isnan(sh) or not ((tm == "A" and sh <= 0.3) or (tm == "B" and sh >= 0.7)):
                continue
            rk = pr.ranking(side_embedding(cams, tr, kk[:n_piece], P.reid_min_boxes), kk[0], kk[-1])
            if not rk:
                continue
            res = sorted(((v, r) for r, v in rk.items()), reverse=True)
            own = rk.get(q)
            if res[0][1] != q and (own is None or res[0][0] - own >= P.post_margin):
                drops.append((q, kk))
    for q, kk in drops:
        cut_points(ids[q], kk)
    return len(drops)


def _junctions_ok(qk: np.ndarray, Q: Track, tr: Track, k0: int, k1: int, lo: int, P: ClosedParams,
                  rate: float) -> bool:
    """Both junctions of a piece k0..k1 of tr with identity Q's neighbouring box points (frames qk, the piece's span
    free of them) reachable at a walking-to-running pace: <= 1 m + post_fill_v m/s * dt, and <= 10 m within 10 s."""
    for jj, kt in ((lo - 1, k0), (lo, k1)):
        if 0 <= jj < len(qk):
            dt = abs(int(qk[jj]) - kt) / rate
            d = float(np.linalg.norm(Q[int(qk[jj])].xy - tr[kt].xy))
            if d > 1.0 + P.post_fill_v * dt or (dt <= 10 and d > 10):
                return False
    return True


def post_move(ids: list[Track], teams: list[str], tracklets: list[Track], cams: dict[str, CamBoxes],
              P: ClosedParams, rate: float) -> int:
    """ReID re-homing of whole runs: consecutive source pieces (>= post_move_min_s each) of identity p whose ReID
    prefers the same other identity q form a run. The longest sub-run of whole pieces that passes every gate moves to
    q: pooled ReID to q >= post_cos, >= post_margin above p (p without a prototype counts as no match) and q the
    best; q has no box point in the sub-run's span; both junctions with q reachable (_junctions_ok). Typical case: a
    bib-less player held by a slot of the other team while that slot's real owner sat in the spare. Returns moves."""
    box2tl = _box_owner(tracklets)
    pr = _Protos(ids, cams, P, rate)
    n_piece = int(round(PIECE_S * rate))
    move_min = int(round(P.post_move_min_s * rate))
    moves = 0
    for p in range(len(ids)):
        tr = ids[p]
        runs = []
        for kk, _ in source_runs(tr, box2tl):
            if len(kk) < move_min:
                runs.append(None)
                continue
            rk = pr.ranking(side_embedding(cams, tr, kk[:n_piece], P.reid_min_boxes), kk[0], kk[-1])
            if not rk:
                runs.append(None)
                continue
            q = max(rk, key=rk.get)
            runs.append((kk, q) if q != p else None)
        groups, cur = [], None
        for x in runs + [None]:
            if x is not None and cur is not None and x[1] == cur[1]:
                cur = (cur[0] + [x[0]], cur[1])
                continue
            if cur is not None:
                groups.append(cur)
            cur = None if x is None else ([x[0]], x[1])
        for segs, q in groups:
            Q = ids[q]
            qk = np.array(sorted(k for k, pt in Q.items() if pt.boxes), int)
            subs = sorted(((i, j) for i in range(len(segs)) for j in range(i + 1, len(segs) + 1)),
                          key=lambda ij: -sum(len(x) for x in segs[ij[0]:ij[1]]))
            for i, j in subs:                                       # the whole run first, then shorter sub-runs
                kk = [k for x in segs[i:j] for k in x]
                if len(kk) < move_min:
                    continue
                k0, k1 = kk[0], kk[-1]
                lo, hi = np.searchsorted(qk, k0), np.searchsorted(qk, k1, side="right")
                if hi > lo or not _junctions_ok(qk, Q, tr, k0, k1, lo, P, rate):
                    continue
                rk = pr.ranking(side_embedding(cams, tr, kk[:: max(1, len(kk) // 120)], P.reid_min_boxes), k0, k1)
                sq, sp = rk.get(q), rk.get(p)
                if sq is None or sq < P.post_cos or (sp is not None and sq - sp < P.post_margin) \
                        or max(rk, key=rk.get) != q:
                    continue
                pts = {k: tr[k] for k in kk}
                cut_points(tr, kk)
                for k in [k for k in Q if k0 <= k <= k1]:           # q's box-less fill over the span
                    Q.pop(k)
                Q.update(pts)
                ids[q] = dict(sorted(Q.items()))
                moves += 1
                break
    return moves


def post_fill(ids: list[Track], teams: list[str], tracklets: list[Track], cams: dict[str, CamBoxes], court: Court,
              P: ClosedParams, rate: float) -> int:
    """Fill identity holes with UNUSED input tracklets (none of their boxes in any identity) that ReID clearly
    places: >= post_fill_min_s long, >= post_fill_onpitch of the points inside the touchline band, never within
    post_fill_dup_m of another identity's point on > 20 % of its frames (a second box of a tracked person); the best
    identity (>= post_cos and >= post_margin above the runner-up) must have no box point in the span and be reachable
    at both junctions (_junctions_ok). With post_fill_trim, when that identity does have box points inside the span,
    the tracklet's longest stretch lying in one of the identity's gaps is filled instead (>= post_fill_min_s,
    re-ranked by ReID on the stretch, same gates). This puts a bib-less player back into his own identity whatever
    his labels say, and leaves out people ReID cannot place. Longest candidates first. Returns fills."""
    used = {tuple(b) for tr in ids for p in tr.values() for b in p.boxes}
    pr = _Protos(ids, cams, P, rate)
    n_piece = int(round(PIECE_S * rate))
    W = court.width
    pos = []
    for tr in ids:
        ks = np.array(sorted(k for k, p in tr.items() if p.boxes), int)
        pos.append((ks, np.array([tr[int(k)].xy for k in ks]) if len(ks) else np.zeros((0, 2))))
    cands = []
    for T in tracklets:
        if len(T) < P.post_fill_min_s * rate or any(tuple(b) in used for p in T.values() for b in p.boxes):
            continue
        ks = sorted(T)
        xy = np.array([T[k].xy for k in ks])
        if np.mean((xy[:, 1] >= 0.75) & (xy[:, 1] <= W - 0.75)) < P.post_fill_onpitch:
            continue
        cands.append((len(ks), ks, T))
    cands.sort(key=lambda c: -c[0])
    fills = 0
    for _, ks, T in cands:
        if any(tuple(b) in used for p in T.values() for b in p.boxes):
            continue
        k0, k1 = ks[0], ks[-1]
        dup = 0
        for pk, pxy in pos:
            if not len(pk):
                continue
            i = np.searchsorted(pk, ks)
            ok = (i < len(pk)) & (pk[np.minimum(i, len(pk) - 1)] == np.array(ks))
            if ok.any():
                d = np.linalg.norm(pxy[i[ok]] - np.array([T[k].xy for k, o in zip(ks, ok) if o]), axis=1)
                dup = max(dup, int((d < P.post_fill_dup_m).sum()))
        if dup > 0.2 * len(ks):
            continue
        rk = pr.ranking(side_embedding(cams, T, ks[:n_piece], P.reid_min_boxes), k0, k1)
        if len(rk) < 2:
            continue
        res = sorted(((v, r) for r, v in rk.items()), reverse=True)
        (sb, q), (s2, _) = res[0], res[1]
        if sb < P.post_cos or sb - s2 < P.post_margin:
            continue
        pk, pxy = pos[q]
        sub = ks
        lo, hi = np.searchsorted(pk, k0), np.searchsorted(pk, k1, side="right")
        if hi > lo:                                  # q has points inside the span
            if not P.post_fill_trim:
                continue
            karr = np.array(ks)
            ins = np.searchsorted(pk, karr)
            occ = (ins < len(pk)) & (pk[np.minimum(ins, len(pk) - 1)] == karr)
            best = []
            for g in np.unique(ins[~occ]):           # frames between the same two box points of q
                kk = [int(k) for k in karr[(ins == g) & ~occ]]
                if len(kk) > len(best):
                    best = kk
            if len(best) < P.post_fill_min_s * rate:
                continue
            sub = best
            rk = pr.ranking(side_embedding(cams, T, sub[:n_piece], P.reid_min_boxes), sub[0], sub[-1])
            if len(rk) < 2:
                continue
            res = sorted(((v, r) for r, v in rk.items()), reverse=True)
            (sb, q2), (s2, _) = res[0], res[1]
            if q2 != q or sb < P.post_cos or sb - s2 < P.post_margin:
                continue
            k0, k1 = sub[0], sub[-1]
            lo, hi = np.searchsorted(pk, k0), np.searchsorted(pk, k1, side="right")
            if hi > lo:
                continue
        if not _junctions_ok(pk, ids[q], T, k0, k1, lo, P, rate):
            continue
        tr = ids[q]
        for k in [k for k in tr if k0 <= k <= k1]:
            tr.pop(k)
        tr.update({k: T[k] for k in sub})
        ids[q] = dict(sorted(tr.items()))
        nk = np.array(sorted(k for k, p in ids[q].items() if p.boxes), int)
        pos[q] = (nk, np.array([ids[q][int(k)].xy for k in nk]))
        used.update(tuple(b) for k in sub for b in T[k].boxes)
        fills += 1
    return fills


def post_checks(ids: list[Track], teams: list[str], tracklets: list[Track], cams: dict[str, CamBoxes],
                court: Court, P: ClosedParams, rate: float) -> tuple[list[Track], list[str], dict[str, int]]:
    """The match-level ReID steps on the chained identities (in place), in order: post_check (up to post_rounds
    rounds, until nothing is removed), post_move (likewise), post_fill followed by post_check again. Identities left
    empty are dropped. Returns (identities, their teams, {"dropped", "moved", "filled"} counts)."""
    n = {"dropped": 0, "moved": 0, "filled": 0}

    def check() -> None:
        for _ in range(P.post_rounds):
            d = post_check(ids, teams, tracklets, cams, P, rate)
            n["dropped"] += d
            if not d:
                break
    if P.post_check:
        check()
    if P.post_move:
        for _ in range(P.post_rounds):
            m = post_move(ids, teams, tracklets, cams, P, rate)
            n["moved"] += m
            if not m:
                break
    if P.post_fill:
        n["filled"] += post_fill(ids, teams, tracklets, cams, court, P, rate)
        if P.post_check:
            check()
    keep = [q for q, tr in enumerate(ids) if tr]
    return [ids[q] for q in keep], [teams[q] for q in keep], n
