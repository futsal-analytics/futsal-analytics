"""Guards around the closed-set linker: pipeline.slot_guards (parked people, bib-flip eligibility, ReID veto,
match-level ReID check) and the spare-slot tidy-up in pipeline.link_closed (_tidy_slots).

Each rule on a small synthetic scene: one camera over the 40 x 20 m pitch (the calibration of test_link_closed),
people given as positions per grid frame with their own ReID look and shirt label ('A' = bib, 'B' = no bib).
"""
import numpy as np
import pytest

pytest.importorskip("scipy")

from futsal.court import Court
from futsal.pipeline import link_closed as lc
from futsal.pipeline import slot_guards as sg
from futsal.pipeline.boxes import TrackPoint, build_cam_boxes
from futsal.pipeline.detect import Detection
from test_link_closed import CAL, box_of

COURT = Court()
RATE = 10.0
P = lc.ClosedParams()


def look(seed: int) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=512)
    return v / np.linalg.norm(v)


def line(k0: int, k1: int, p0, v=(0.0, 0.0)):
    """Frames k0..k1 and positions p0 + v * (k - k0) / RATE (v in m/s)."""
    ks = np.arange(k0, k1 + 1)
    return ks, np.asarray(p0, float) + np.outer((ks - k0) / RATE, v)


def make_cams(pieces):
    """pieces: [(frames, xy (n, 2), look, shirt label)] -> (cams, one Track per piece). Box i of the camera is the
    i-th (piece, frame) in order; every box gets the piece's look plus a little noise."""
    rng = np.random.default_rng(0)
    dets, meta = [], []
    for p, (ks, xy, lk, tm) in enumerate(pieces):
        for k, q in zip(ks, xy):
            b = box_of(q)
            e = lk + rng.normal(0, 0.01, len(lk))
            dets.append(Detection(int(k), k / RATE, (b[0] + b[2]) / 2, b[3], 0.9, None, b[3] - b[1], None, b,
                                  (e / np.linalg.norm(e)).astype(np.float32)))
            meta.append((p, int(k), tm))
    cam = build_cam_boxes("cam1", dets, CAL, 0.0, 0.0, 0.0, RATE, COURT)
    cam.team = np.array([tm for _, _, tm in meta], dtype="<U1")
    tracks = [{} for _ in pieces]
    for i, (p, k, _) in enumerate(meta):
        tracks[p][k] = TrackPoint(cam.xy[i].copy(), [("cam1", i)])
    return {"cam1": cam}, tracks


def tl_of(tr, team):
    return lc._Tl(tr, np.array(sorted(tr), int), team, None)


def ctx_of(cams, tracks):
    return lc._Ctx(cams, RATE, COURT, min(min(t) for t in tracks), max(max(t) for t in tracks))


def plain(ks, xy):
    return {int(k): TrackPoint(np.asarray(q, float), []) for k, q in zip(ks, xy)}


# ---------------------------------------------------------------------------------------------------------------
# People parked off the pitch
# ---------------------------------------------------------------------------------------------------------------

def test_parked_bench_person_dropped_but_kick_in_and_keeper_kept():
    j = lambda ks: 0.05 * np.c_[np.sin(ks / 7), np.cos(ks / 5)]           # standing still, a little foot noise
    ks = np.arange(600)
    bench = plain(ks, np.array([20.0, -0.5]) + j(ks))                     # 60 s just behind the touchline
    keeper = plain(ks, np.array([0.8, 10.0]) + j(ks))                     # inside the pitch at the goal line
    k1, xy1 = line(100, 129, (10.0, 0.2))                                 # kick-in: 3 s on the line ...
    k2, xy2 = line(130, 229, (10.0, 0.2), (0.0, 1.5))                     # ... then into the pitch
    kick_in = plain(np.r_[k1, k2], np.r_[xy1, xy2])
    k3, xy3 = line(0, 399, (25.0, -0.6))                                  # a substitute waits 40 s ...
    k4, xy4 = line(400, 499, (25.0, -0.6), (0.0, 1.5))                    # ... and comes on
    sub = plain(np.r_[k3, k4], np.r_[xy3 + j(k3), xy4])
    out, n = sg.drop_parked([bench, keeper, kick_in, sub], P, COURT, RATE)
    assert out[0] is keeper and out[1] is kick_in                         # bench gone, keeper and kick-in untouched
    (came_on,) = out[2:]
    assert min(came_on) >= 395 and set(range(410, 500)) <= set(came_on)  # his waiting is dropped, his play kept
    assert n == len(bench) + len(sub) - len(came_on)
    # switched off: nothing dropped
    from dataclasses import replace
    assert sg.drop_parked([bench], replace(P, park_hold_s=0.0), COURT, RATE) == ([bench], 0)


def test_parked_mask_needs_the_spot_held_for_hold_s():
    ks = np.arange(400)
    xy = np.tile([20.0, -0.5], (400, 1))
    assert not sg.parked_mask(ks[:200], xy[:200], COURT, hold_s=60.0).any()   # 20 s: < 50 % of any 60 s
    assert sg.parked_mask(ks, xy, COURT, hold_s=30.0).all()               # 40 s: >= 50 % of the 30 s before or after
    inside = np.tile([20.0, 1.0], (400, 1))                               # the same stay 1 m inside the pitch
    assert not sg.parked_mask(ks, inside, COURT, hold_s=30.0).any()


# ---------------------------------------------------------------------------------------------------------------
# Spare slot: re-home, prune
# ---------------------------------------------------------------------------------------------------------------

def _spare_scene():
    """Team A slot 0 holds a player for 0-9.9 s; his continuation 10.6-19.9 s and, later, a stranger elsewhere
    (23-27.9 s) sit in team A's spare (slot 5)."""
    pieces = [line(0, 99, (5.0, 5.0), (1.0, 0.0)) + (look(1), "A"),
              line(106, 199, (15.6, 5.0), (1.0, 0.0)) + (look(1), "A"),
              line(230, 279, (35.0, 15.0)) + (look(2), "A")]
    cams, tr = make_cams(pieces)
    long_ = [tl_of(t, "A") for t in tr]
    slot_team = ["A"] * 6 + ["B"] * 6
    is_spare = [q % 6 == 5 for q in range(12)]
    slots = [{} for _ in slot_team]
    owner = [{} for _ in slot_team]
    for t, s in ((0, 0), (1, 5), (2, 5)):
        slots[s].update(tr[t])
        owner[s].update({k: t for k in tr[t]})
    return cams, tr, long_, slot_team, is_spare, slots, owner


def test_spare_piece_rehomed_into_the_slot_it_continues():
    cams, tr, long_, slot_team, is_spare, slots, owner = _spare_scene()
    st = lc.ClosedStats()
    lc._tidy_slots(slots, owner, slot_team, is_spare, long_, [], ctx_of(cams, tr), P, st)
    assert sorted(slots[0]) == sorted(tr[0]) + sorted(tr[1])              # the continuation joined its slot
    assert {owner[0][k] for k in tr[1]} == {1} and st.rehomed == 1
    assert not slots[5] and st.spare_dropped == 1                         # the 5 s stranger: < spare_min_s, pruned


def test_spare_keeps_what_continues_no_slot():
    from dataclasses import replace
    cams, tr, long_, slot_team, is_spare, slots, owner = _spare_scene()
    st = lc.ClosedStats()
    lc._tidy_slots(slots, owner, slot_team, is_spare, long_, [], ctx_of(cams, tr), replace(P, spare_min_s=0.0), st)
    assert sorted(slots[5]) == sorted(tr[2]) and st.rehomed == 1         # the stranger stays a spare run of 5 s
    st = lc.ClosedStats()
    cams, tr, long_, slot_team, is_spare, slots, owner = _spare_scene()
    lc._tidy_slots(slots, owner, slot_team, is_spare, long_, [], ctx_of(cams, tr),
                   replace(P, spare_min_s=0.0, spare_run_min_s=6.0), st)
    assert not slots[5]                                                   # a run shorter than spare_run_min_s goes


# ---------------------------------------------------------------------------------------------------------------
# Bib flips: cross-team eligibility
# ---------------------------------------------------------------------------------------------------------------

def _flip_scene():
    pieces = [
        # 0 -> 1: one person, bib on 0.3 s after the 'B' piece ends, 0.6 m on: a bib flip
        line(0, 49, (10.0, 10.0), (2.0, 0.0)) + (look(1), "B"),
        line(52, 149, (20.4, 10.0), (2.0, 0.0)) + (look(1), "A"),
        # 2 -> 3: the same tight hand-over, but two different people by ReID
        line(200, 249, (10.0, 5.0), (2.0, 0.0)) + (look(2), "B"),
        line(252, 349, (20.4, 5.0), (2.0, 0.0)) + (look(3), "A"),
        # 4 -> 5: a keeper-like 'B' piece (no bib at the goal) handing over to an 'A' anchor
        line(400, 449, (1.0, 10.0)) + (look(4), "B"),
        line(452, 549, (1.2, 10.0), (0.3, 0.0)) + (look(4), "A"),
        # 6 -> 7: same look, but 1.1 s apart: no tight hand-over
        line(600, 649, (10.0, 15.0), (1.0, 0.0)) + (look(5), "B"),
        line(661, 709, (16.1, 15.0), (1.0, 0.0)) + (look(5), "A"),
    ]
    cams, tr = make_cams(pieces)
    tls = [tl_of(t, tm) for t, (_, _, _, tm) in zip(tr, pieces)]
    return cams, tr, tls


def test_cross_team_only_via_a_reid_consistent_direct_hand_over():
    from dataclasses import replace
    cams, tr, tls = _flip_scene()
    allowed, n = sg.allowed_teams(tls, ctx_of(cams, tr), P, {})
    assert allowed[0] == allowed[1] == {"A", "B"}                         # the bib flip, both ways
    assert (allowed[2], allowed[3]) == ({"B"}, {"A"})                     # ReID says two people
    assert (allowed[6], allowed[7]) == ({"B"}, {"A"})                     # not a tight hand-over
    assert allowed[4] == {"A", "B"}                                       # keeper rule off by default ...
    allowed, _ = sg.allowed_teams(tls, ctx_of(cams, tr), replace(P, keeper_x_m=4.0), {})
    assert allowed[4] == {"B"} and allowed[0] == {"A", "B"}               # ... a keeper is never cross-eligible
    allowed, _ = sg.allowed_teams(tls, ctx_of(cams, tr), replace(P, cross_cos=None), {})
    assert allowed[2] == {"A", "B"}                                       # without the ReID gate it would be
    # a 'U' tracklet takes both teams; the anchor must be confident and long enough
    assert sg.allowed_teams([tl_of(tr[0], "U")], ctx_of(cams, tr), P, {})[0] == [{"A", "B"}]
    allowed, _ = sg.allowed_teams(tls, ctx_of(cams, tr), replace(P, anchor_min_s=20.0), {})
    assert allowed[0] == {"B"}


def test_cross_team_slots_pay_cross_pen():
    cams, tr, tls = _flip_scene()
    slot_team = ["A"] * 6 + ["B"] * 6
    var = {(0, 0): 0, (0, 6): 1}                                          # 'B' tracklet 0 in an A slot / a B slot
    c = lc._costs(tls, var, [q % 6 == 5 for q in range(12)], [None] * 12, P, slot_team)
    assert c[0] - c[1] == pytest.approx(len(tls[0]) * P.cross_pen)
    var_static = lc._build_static(tls[:2], slot_team, P, ctx_of(cams, tr))[0]
    assert {s for t, s in var_static if t == 0} == set(range(12))         # the flip may take every slot


# ---------------------------------------------------------------------------------------------------------------
# ReID veto
# ---------------------------------------------------------------------------------------------------------------

def test_reid_veto_forbids_loose_hand_overs_between_different_people():
    from dataclasses import replace
    pieces = [line(0, 49, (10.0, 10.0), (2.0, 0.0)) + (look(1), "A"),
              line(60, 109, (21.0, 10.0), (2.0, 0.0)) + (look(2), "A"),   # 1.1 s later, another person
              line(60, 109, (21.0, 12.0), (2.0, 0.0)) + (look(1), "A"),   # 1.1 s later, the same person
              line(51, 100, (20.2, 8.0), (2.0, 0.0)) + (look(2), "A"),    # 0.2 s later, another person, 5 s long
              line(51, 60, (20.2, 6.0), (2.0, 0.0)) + (look(2), "A")]     # 0.2 s later, another person, 1 s long
    cams, tr = make_cams(pieces)
    A, other, same, tight, short = [tl_of(t, "A") for t in tr]
    veto = lambda b, p=P: sg.reid_veto(A, b, cams, p, RATE, {})
    assert veto(other) and not veto(same)
    assert not veto(tight)                                                # tight and long: left to the motion terms
    assert veto(short)                                                    # a short piece is not
    assert not veto(other, replace(P, reid_veto_cos=None))
    # in the MILP: the pair gets an exclusion row instead of a link
    counts = lc._build_static([A, other], ["A"] * 6 + ["B"] * 6, P, ctx_of(cams, tr))[5]
    assert counts[2] == 1
    counts = lc._build_static([A, same], ["A"] * 6 + ["B"] * 6, P, ctx_of(cams, tr))[5]
    assert counts[2] == 0


# ---------------------------------------------------------------------------------------------------------------
# Match-level ReID check
# ---------------------------------------------------------------------------------------------------------------

def test_post_check_removes_a_wrong_team_piece_that_reid_gives_to_another_identity():
    from dataclasses import replace
    pieces = [line(0, 299, (10.0, 10.0), (0.02, 0.0)) + (look(1), "A"),   # X (bib)
              line(300, 349, (16.0, 10.0)) + (look(2), "B"),              # Y (no bib) inside X's identity
              line(350, 599, (16.0, 10.0), (0.02, 0.0)) + (look(1), "A"),
              line(0, 299, (30.0, 5.0)) + (look(2), "B"),                 # Y's own identity
              line(350, 599, (30.0, 5.0)) + (look(2), "B")]
    cams, tr = make_cams(pieces)
    ids = [{**tr[0], **tr[1], **tr[2]}, {**tr[3], **tr[4]}]
    ids = [dict(sorted(t.items())) for t in ids]
    p = replace(P, post_min_pts=100)
    assert sg.post_check(ids, ["A", "B"], tr, cams, p, RATE) == 1
    assert sorted(ids[0]) == sorted(tr[0]) + sorted(tr[2]) and len(ids[1]) == 550
    # the same piece in a 'B' identity of its own look is left alone
    ids = [dict(sorted({**tr[3], **tr[1], **tr[4]}.items()))]
    assert sg.post_check(ids, ["B"], tr, cams, p, RATE) == 0
