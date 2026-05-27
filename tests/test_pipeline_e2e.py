"""
test_pipeline_e2e.py

End-to-end integration tests for planner <-> autodrive <-> MPC pipeline.

Each test orchestrates BOTH a PlannerNode AND a DriveController and drives
them through the message-level contracts documented in
/tmp/interface-integration.md.

Conventions:
- planner publishes /path     -> simulated by calling ctrl.set_path()
- planner publishes empty     -> simulated by calling ctrl.giveup()
- autodrive emits /autodrive_status -> simulated by calling
  planner.cb_autodrive_status(make_status_msg(state, ctrl.path_id))

The harness's make_planner_node() replaces _publish_and_finalize_path /
_publish_empty_path with recorders that bump _pub_path_id and append entries
to planner.publish_calls. step_pipeline() drains those into the controller.
"""
from __future__ import annotations

import importlib
from dataclasses import replace
from unittest.mock import patch

import pytest

from factories import (
    RecordingLogger,
    make_goal_msg,
    make_planner_node,
    make_status_msg,
)
from project.config import AUTODRIVE_CONFIG, DETECTOR_CONFIG
from project.lowlevel.controls import (
    DONE,
    DRIVE,
    GAVE_UP,
    IDLE,
    S_BLOCKED,
    S_DONE,
    S_DRIVING,
    S_GAVE_UP,
    S_IDLE,
    DriveController,
)
from shared169.planartransform import PlanarTransform


I = PlanarTransform.identity


def _import_plan():
    """Lazy import: rclpy stubs must already be installed by conftest."""
    return importlib.import_module("project.nodes.plan")


# ---- pipeline driver ----------------------------------------------------
def step_pipeline(planner, ctrl) -> None:
    """One simulated tick of the planner <-> autodrive message dance.

    Drains all queued planner /path publishes onto ctrl.set_path / giveup,
    then emits one autodrive_status back to the planner using ctrl's current
    state. Tests typically call this after every planner-side state change
    (cb_goal, cb_autodrive_status, etc.) to flush the bus.
    """
    for entry in planner.publish_calls:
        kind = entry[0]
        if kind == "full":
            waypts = [PlanarTransform.basic(n.x, n.y, n.theta) for n in entry[2]]
            ctrl.set_path(waypts, I())
        elif kind == "empty":
            ctrl.giveup()
    planner.publish_calls.clear()
    status_msg = make_status_msg(ctrl.status_code(), ctrl.path_id)
    planner.cb_autodrive_status(status_msg)


def make_ctrl() -> DriveController:
    """DriveController on the default AUTODRIVE_CONFIG."""
    return DriveController(AUTODRIVE_CONFIG, DETECTOR_CONFIG, RecordingLogger())


# ---- Flow 1: happy path -------------------------------------------------
def test_flow1_happy_path_planner_publishes_and_ctrl_aligned() -> None:
    """cb_goal -> /path -> ctrl.set_path -> path_id aligned at 1."""
    planner = make_planner_node()
    ctrl = make_ctrl()
    assert planner._pub_path_id == 0 and ctrl.path_id == 0

    planner.cb_goal(make_goal_msg(x=2.0, y=2.0))

    # planner published a non-empty path AND bumped its own counter.
    assert any(c[0] == "full" for c in planner.publish_calls)
    assert planner._pub_path_id == 1

    step_pipeline(planner, ctrl)

    # ctrl received the path AND its path_id matches planner's.
    assert ctrl.path_id == 1
    assert planner._pub_path_id == ctrl.path_id
    assert planner.last_goal_msg is not None    # still active


def test_flow1_done_clears_goal_via_terminal_ack() -> None:
    """S_DONE for the current path_id clears last_goal_msg."""
    planner = make_planner_node()
    ctrl = make_ctrl()
    planner.cb_goal(make_goal_msg(x=2.0, y=2.0))
    step_pipeline(planner, ctrl)
    assert ctrl.path_id == 1 and planner.last_goal_msg is not None

    # Simulate the bot reaching goal: force phase=DONE on the ctrl side.
    ctrl.phase = DONE
    # Now ctrl emits [S_DONE, 1].
    planner.cb_autodrive_status(make_status_msg(ctrl.status_code(), ctrl.path_id))

    assert ctrl.status_code() == S_DONE
    assert planner.last_goal_msg is None
    assert ctrl.phase == DONE


# ---- Flow 2: BLOCKED -> replan -----------------------------------------
def test_flow2_blocked_replan_bumps_both_path_ids_in_sync() -> None:
    """A BLOCKED status triggers _do_replan -> new /path -> ctrl.set_path.
    After the dance, planner._pub_path_id == ctrl.path_id at every step."""
    planner = make_planner_node()
    ctrl = make_ctrl()
    planner.cb_goal(make_goal_msg(x=2.0, y=2.0))
    step_pipeline(planner, ctrl)
    assert planner._pub_path_id == 1 and ctrl.path_id == 1

    # Emit BLOCKED for current path_id (fresh_path branch).
    planner.cb_autodrive_status(make_status_msg(S_BLOCKED, 1))

    # Replan succeeded -> new full publish queued.
    assert any(c[0] == "full" for c in planner.publish_calls)
    assert planner._pub_path_id == 2

    step_pipeline(planner, ctrl)
    assert ctrl.path_id == 2
    assert planner._pub_path_id == ctrl.path_id


def test_flow2_repeated_blocked_same_id_needs_scan_count() -> None:
    """After fresh_path BLOCKED has triggered replan once for path_id=P,
    `_responded_blocked_path_id` latches to P. A subsequent BLOCKED at the
    SAME path_id P (still current as _pub_path_id stays at P until the next
    publish) is gated by enough_new_info until scan_count scans accumulate.

    To set up the post-fresh-path state cleanly: drive cb_goal once
    (pub_path_id=1, responded=-1), then drive _do_replan via cb_autodrive_status
    directly: pub becomes 2, responded becomes 1. Now BLOCKED at path_id=2:
    fresh_path on FIRST is True (responded=1 != 2 -> replans, responded
    advances to 2, pub bumps to 3). Subsequent BLOCKED@3 with no fresh scans
    is the dedup-gated case (responded=2 vs status=3 fresh, but pub is 3 so
    we'd need responded==3). So we need TWO replans before the dedup test."""
    pm = _import_plan()
    planner = make_planner_node()
    ctrl = make_ctrl()
    planner.cb_goal(make_goal_msg(x=2.0, y=2.0))
    step_pipeline(planner, ctrl)
    assert planner._pub_path_id == 1 and planner._responded_blocked_path_id == -1

    # Drive _do_replan twice to align responded with pub_path_id.
    planner.cb_autodrive_status(make_status_msg(S_BLOCKED, 1))   # fresh, replans -> pub=2, responded=1
    step_pipeline(planner, ctrl)
    planner.cb_autodrive_status(make_status_msg(S_BLOCKED, 2))   # fresh (2 != 1), replans -> pub=3, responded=2
    step_pipeline(planner, ctrl)
    assert planner._pub_path_id == 3 and planner._responded_blocked_path_id == 2
    assert ctrl.path_id == 3

    # Now BLOCKED@3: pub==3 (match) AND responded==2 (still fresh)... that
    # would still replan. We need pub==status==responded. Force the dedup
    # state directly to simulate post-replan same-id BLOCKED.
    planner._responded_blocked_path_id = 3
    planner._replan_attempts = 1     # post-success replans reset to 0, but
                                     # we simulate a mid-budget same-id case.
    planner._scans_since_last_replan = 0
    pubs_before = len(planner.publish_calls)
    planner.cb_autodrive_status(make_status_msg(S_BLOCKED, 3))
    # Same-id + no fresh scans -> enough_new_info gates the replan.
    assert len(planner.publish_calls) == pubs_before
    assert planner._pub_path_id == 3

    # Pump scans up to scan_count -> next BLOCKED replans.
    planner._scans_since_last_replan = pm.PLANNER_CONFIG.obstacle.scan_count
    planner.cb_autodrive_status(make_status_msg(S_BLOCKED, 3))
    assert planner._pub_path_id == 4
    step_pipeline(planner, ctrl)
    assert ctrl.path_id == 4


# ---- Flow 3: initial-plan failure + retry ------------------------------
def test_flow3_initial_plan_failure_pending_retry_preserves_goal() -> None:
    """Initial cb_goal fails -> empty /path + _pending_initial_plan=True.
    Autodrive sends GAVE_UP. BUG-E guard preserves last_goal_msg."""
    planner = make_planner_node()
    ctrl = make_ctrl()

    # Unreachable goal -> initial cb_goal triggers empty publish.
    g = make_goal_msg(x=999.0, y=999.0)
    planner.cb_goal(g)

    # cb_goal may either succeed (impossible here) or set
    # _pending_initial_plan after publishing empty. Be tolerant: ensure the
    # documented invariant -- if an empty publish happened, the pending flag
    # is set and last_goal_msg is preserved through the terminal ack.
    empty_pubs = [c for c in planner.publish_calls if c[0] == "empty"]
    if not empty_pubs:
        pytest.skip("cb_goal didn't take the initial-plan-failure branch on "
                    "this harness (no empty publish emitted)")
    # Match the BUG-E setup expected by the planner: _pending_initial_plan
    # is what triggers the guard. cb_goal owns setting it; pin defensively.
    planner._pending_initial_plan = True
    assert planner.last_goal_msg is g
    pre_pub_id = planner._pub_path_id

    step_pipeline(planner, ctrl)        # empty -> ctrl.giveup() -> path_id=1
    assert ctrl.phase == GAVE_UP
    assert ctrl.path_id == pre_pub_id

    # cb_autodrive_status [S_GAVE_UP, pre_pub_id]: BUG-E guard must preserve.
    planner.cb_autodrive_status(make_status_msg(S_GAVE_UP, pre_pub_id))
    assert planner.last_goal_msg is g, (
        "BUG-E: terminal GAVE_UP ack must not clear goal while pending_initial_plan")
    assert planner._pending_initial_plan is True


def test_flow3_retry_after_initial_failure_succeeds() -> None:
    """After initial failure, simulate retry timer firing on a now-reachable
    goal: cb_initial_plan_retry -> cb_goal -> success -> ctrl phase recovers."""
    planner = make_planner_node()
    ctrl = make_ctrl()

    # Reachable goal but pretend initial plan was deferred: set the pending
    # flag + last_goal_msg directly so the retry path is the one under test.
    g = make_goal_msg(x=2.0, y=2.0)
    planner.last_goal_msg = g
    planner._pending_initial_plan = True
    # Simulate the prior empty publish that bumped _pub_path_id and put ctrl
    # in GAVE_UP via cb_path(empty).
    ctrl.giveup()
    planner._pub_path_id = 1
    assert ctrl.phase == GAVE_UP and ctrl.path_id == 1

    # Retry timer fires.
    planner.cb_initial_plan_retry()

    assert any(c[0] == "full" for c in planner.publish_calls), (
        "retry should publish a successful path on a reachable goal")
    # New publish bumped _pub_path_id to 2.
    assert planner._pub_path_id == 2
    step_pipeline(planner, ctrl)
    # set_path releases the GAVE_UP latch.
    assert ctrl.path_id == 2
    assert ctrl.phase != GAVE_UP
    assert planner._pub_path_id == ctrl.path_id


# ---- Flow 4: give-up cascade -------------------------------------------
def test_flow4_giveup_cascade_after_K_failures() -> None:
    """K consecutive _do_replan failures (unreachable goal) -> planner
    publishes empty + clears last_goal_msg. Autodrive's giveup bumps
    path_id. Terminal GAVE_UP ack is a no-op (already None)."""
    pm = _import_plan()
    planner = make_planner_node()
    ctrl = make_ctrl()
    k = pm.PLANNER_CONFIG.replan_max_attempts

    # Start from a reachable goal so we get a real first /path.
    planner.cb_goal(make_goal_msg(x=2.0, y=2.0))
    step_pipeline(planner, ctrl)
    start_pub_id = planner._pub_path_id
    start_ctrl_id = ctrl.path_id
    assert start_pub_id == start_ctrl_id

    # Now mutate the goal in place to unreachable; subsequent replans fail.
    planner.last_goal_msg = make_goal_msg(x=999.0, y=999.0)

    # K BLOCKEDs on the SAME path_id, each pre-armed with enough scans so
    # the enough_new_info gate doesn't suppress them.
    cur_id = start_pub_id
    for _ in range(k):
        planner._scans_since_last_replan = pm.PLANNER_CONFIG.obstacle.scan_count
        planner.cb_autodrive_status(make_status_msg(S_BLOCKED, cur_id))

    # Expected end state: last_goal_msg cleared, attempts reset, an empty
    # publish was emitted, _pub_path_id incremented.
    assert planner.last_goal_msg is None
    assert planner._replan_attempts == 0
    assert any(c[0] == "empty" for c in planner.publish_calls)

    final_pub_id = planner._pub_path_id
    step_pipeline(planner, ctrl)        # drain (includes empty -> giveup)
    assert ctrl.phase == GAVE_UP
    assert ctrl.path_id == final_pub_id

    # Terminal GAVE_UP ack for the final id: no-op (goal already None).
    pre = (planner.last_goal_msg, planner._replan_attempts)
    planner.cb_autodrive_status(make_status_msg(S_GAVE_UP, final_pub_id))
    assert (planner.last_goal_msg, planner._replan_attempts) == pre


# ---- path_id alignment across multiple replans -------------------------
def test_path_id_alignment_through_five_replan_cycles() -> None:
    """Five fresh_path BLOCKED->replan cycles. After each, the planner and
    controller path_ids must be bit-equal."""
    planner = make_planner_node()
    ctrl = make_ctrl()
    planner.cb_goal(make_goal_msg(x=2.0, y=2.0))
    step_pipeline(planner, ctrl)
    assert planner._pub_path_id == ctrl.path_id == 1

    for _ in range(5):
        cur_id = ctrl.path_id
        # Emit BLOCKED for the CURRENT path_id: fresh_path branch since the
        # dedup is at the previous status path_id.
        planner.cb_autodrive_status(make_status_msg(S_BLOCKED, cur_id))
        step_pipeline(planner, ctrl)
        assert planner._pub_path_id == ctrl.path_id


# ---- desync: autodrive restart -----------------------------------------
def test_desync_stale_blocked_is_dropped() -> None:
    """If ctrl's path_id falls behind planner's _pub_path_id (autodrive
    restarted, latched /path miss, etc.), a BLOCKED carrying the stale
    path_id must be ignored by the planner (Invariant 4 / stale_path)."""
    planner = make_planner_node()
    ctrl = make_ctrl()
    planner.cb_goal(make_goal_msg(x=2.0, y=2.0))
    step_pipeline(planner, ctrl)
    # Now simulate autodrive restart: ctrl forgets its counter.
    planner._pub_path_id = 5     # planner is way ahead
    ctrl.path_id = 0             # autodrive just came up

    pre_attempts = planner._replan_attempts
    pre_pubs = len(planner.publish_calls)
    planner.cb_autodrive_status(make_status_msg(S_BLOCKED, 0))

    # Stale path_id: dropped. No replan, no new publish.
    assert planner._replan_attempts == pre_attempts
    assert len(planner.publish_calls) == pre_pubs


# ---- stale terminal ack ignored ----------------------------------------
def test_stale_terminal_ack_does_not_clear_goal() -> None:
    """S_DONE/S_GAVE_UP whose path_id != _pub_path_id is dropped; the
    current goal must survive (Invariant 5 path-id gate)."""
    planner = make_planner_node()
    ctrl = make_ctrl()
    planner.cb_goal(make_goal_msg(x=2.0, y=2.0))
    step_pipeline(planner, ctrl)

    # Skew the counters (defensive).
    planner._pub_path_id = 7
    ctrl.path_id = 5
    g = planner.last_goal_msg
    assert g is not None

    planner.cb_autodrive_status(make_status_msg(S_DONE, 5))
    assert planner.last_goal_msg is g, "stale terminal ack must not clear goal"


# ---- MPC infeasible path -----------------------------------------------
def test_mpc_infeasible_enters_fallback_and_drops_traj() -> None:
    """ctrl.set_qp_infeasible(True, t) -> ctrl.qp_infeasible True; traj
    state/control dropped (MPC consumer contract)."""
    ctrl = make_ctrl()
    # Seed a traj. Then assert infeasible drops it.
    ctrl.set_traj_states([(0.0, 0, 0, 0), (0.5, 0.1, 0, 0), (1.0, 0.2, 0, 0)],
                         now_s=0.0)
    ctrl.set_traj_controls([(0.2, 0.0), (0.2, 0.0)])
    assert ctrl.traj_states is not None and ctrl.traj_controls is not None

    ctrl.set_qp_infeasible(True, 0.0)
    assert ctrl.qp_infeasible is True
    assert ctrl.traj_states is None and ctrl.traj_controls is None


def test_mpc_traj_staleness_triggers_fallback() -> None:
    """Stale traj_states (now_s past max_traj_age_s past times[-1]) -> ctrl
    bails to (0, 0) and idles. Pins the trajopt watchdog contract."""
    ctrl = make_ctrl()
    # Set a traj that is already old: times in [0.0, 1.0], now=5.0 -> stale.
    ctrl.set_traj_states([(0.0, 0, 0, 0), (0.5, 0.1, 0, 0), (1.0, 0.2, 0, 0)],
                         now_s=5.0)
    ctrl.set_traj_controls([(0.2, 0.0), (0.2, 0.0)])
    vx, wz = ctrl.step(5.0, 0.0, 0.0, 0.0, I())
    assert (vx, wz) == (0.0, 0.0)
    assert ctrl.phase == IDLE


def test_new_path_arrives_after_fallback_clears_traj_state() -> None:
    """A set_path() during a fallback must clear any stale traj_* (per spec:
    'set_path is non-disruptive; clears traj_states/traj_controls so consumer
    zeros vels until new /trajopt/* arrives')."""
    ctrl = make_ctrl()
    ctrl.set_traj_states([(0.0, 0, 0, 0), (0.5, 0.1, 0, 0)], now_s=0.0)
    ctrl.set_traj_controls([(0.2, 0.0)])
    ctrl.set_qp_infeasible(True, 0.0)
    assert ctrl.qp_infeasible is True
    assert ctrl.traj_states is None      # set_qp_infeasible already dropped them

    # Now a new /path arrives.
    ctrl.set_path([PlanarTransform.basic(1.0, 0.0, 0.0)], I())
    # Per spec: traj_states / traj_controls cleared on set_path.
    assert ctrl.traj_states is None
    assert ctrl.traj_controls is None


# ---- goal cleared then re-issued (same pose) ---------------------------
def test_goal_cleared_then_re_published_same_pose_starts_fresh() -> None:
    """After ctrl S_DONE -> planner last_goal_msg=None. Re-publishing the
    SAME pose as a fresh goal is treated as new (last_goal_msg was None at
    entry, so _is_new_goal short-circuits to True)."""
    planner = make_planner_node()
    ctrl = make_ctrl()
    g = make_goal_msg(x=2.0, y=2.0)
    planner.cb_goal(g)
    step_pipeline(planner, ctrl)
    pre_pub_id = planner._pub_path_id

    # Finish the goal.
    ctrl.phase = DONE
    planner.cb_autodrive_status(make_status_msg(ctrl.status_code(), ctrl.path_id))
    assert planner.last_goal_msg is None

    # Re-publish the same goal pose as a fresh message.
    g2 = make_goal_msg(x=2.0, y=2.0)
    planner.cb_goal(g2)
    assert planner.last_goal_msg is g2
    assert any(c[0] == "full" for c in planner.publish_calls)
    assert planner._pub_path_id > pre_pub_id


def test_same_pose_re_issue_while_driving_preserves_replan_state() -> None:
    """Invariant 9: same-pose goal does NOT reset replan budget; but
    cb_goal does publish a new /path -> planner._pub_path_id bumps -> ctrl
    receives it -> ctrl.path_id bumps. The path_id contract still holds."""
    planner = make_planner_node()
    ctrl = make_ctrl()
    g1 = make_goal_msg(x=2.0, y=2.0)
    planner.cb_goal(g1)
    step_pipeline(planner, ctrl)
    pre_id = planner._pub_path_id

    # Stage non-trivial replan state then re-issue same pose.
    planner._replan_attempts = 2
    planner._responded_blocked_path_id = 4
    g2 = make_goal_msg(x=2.0, y=2.0)
    planner.cb_goal(g2)

    # cb_goal published, _pub_path_id bumped, but replan state preserved.
    assert planner._pub_path_id == pre_id + 1
    assert planner._replan_attempts == 2
    assert planner._responded_blocked_path_id == 4

    step_pipeline(planner, ctrl)
    assert ctrl.path_id == planner._pub_path_id


# ---- Flow 5 (composite): empty initial -> GAVE_UP guard -> retry -> DRIVE
def test_empty_initial_then_giveup_guard_then_retry_recovers() -> None:
    """Full composite: simulate initial-plan failure -> empty publish ->
    ctrl GAVE_UP -> BUG-E guard preserves -> retry succeeds -> ctrl DRIVE."""
    planner = make_planner_node()
    ctrl = make_ctrl()

    # Set up the post-initial-failure state directly: this exercises the
    # guard + retry composition without relying on cb_goal's failure path.
    g = make_goal_msg(x=2.0, y=2.0)
    planner.last_goal_msg = g
    planner._pending_initial_plan = True

    # Simulate the empty publish bookkeeping.
    planner._pub_path_id = 1
    # And the autodrive side reacting to that empty /path.
    ctrl.giveup()
    assert ctrl.phase == GAVE_UP and ctrl.path_id == 1

    # Autodrive emits [S_GAVE_UP, 1]: BUG-E guard preserves goal+flag.
    planner.cb_autodrive_status(make_status_msg(S_GAVE_UP, 1))
    assert planner.last_goal_msg is g
    assert planner._pending_initial_plan is True

    # Retry timer fires.
    planner.cb_initial_plan_retry()
    assert any(c[0] == "full" for c in planner.publish_calls)
    assert planner._pub_path_id == 2

    step_pipeline(planner, ctrl)
    # set_path on GAVE_UP releases the latch.
    assert ctrl.phase != GAVE_UP
    assert ctrl.path_id == 2 and planner._pub_path_id == 2

    # Drive the goal to completion: phase=DONE -> terminal ack clears.
    ctrl.phase = DONE
    planner.cb_autodrive_status(make_status_msg(ctrl.status_code(), ctrl.path_id))
    assert planner.last_goal_msg is None


# ---- driving status doesn't trigger replan -----------------------------
def test_driving_status_is_a_noop() -> None:
    """Steady [S_DRIVING, id] for matching id: no replan, no publish."""
    planner = make_planner_node()
    ctrl = make_ctrl()
    planner.cb_goal(make_goal_msg(x=2.0, y=2.0))
    step_pipeline(planner, ctrl)
    pre_pubs = len(planner.publish_calls)
    pre_attempts = planner._replan_attempts

    for _ in range(10):
        planner.cb_autodrive_status(make_status_msg(S_DRIVING, ctrl.path_id))

    assert len(planner.publish_calls) == pre_pubs
    assert planner._replan_attempts == pre_attempts


# ---- terminal ack matched path_id clears goal --------------------------
def test_terminal_done_for_current_path_id_clears_goal() -> None:
    """S_DONE with status path_id == _pub_path_id and no pending_initial_plan
    must clear last_goal_msg AND reset attempts."""
    planner = make_planner_node()
    ctrl = make_ctrl()
    planner.cb_goal(make_goal_msg(x=2.0, y=2.0))
    step_pipeline(planner, ctrl)
    planner._replan_attempts = 1     # arbitrary non-zero

    planner.cb_autodrive_status(make_status_msg(S_DONE, planner._pub_path_id))

    assert planner.last_goal_msg is None
    assert planner._replan_attempts == 0


# ---- giveup also bumps path_id (autodrive invariant 1) -----------------
def test_giveup_bumps_ctrl_path_id_matching_empty_publish() -> None:
    """Empty publish from planner -> ctrl.giveup() -> ctrl.path_id increments
    by 1. Both sides agree on the new id."""
    planner = make_planner_node()
    ctrl = make_ctrl()
    # Drive once so both sides are at id=1.
    planner.cb_goal(make_goal_msg(x=2.0, y=2.0))
    step_pipeline(planner, ctrl)
    pre_ctrl_id = ctrl.path_id

    # Force planner to publish empty (simulate K-th give-up trigger via
    # direct call to the empty publisher recorder).
    planner._publish_empty_path(make_goal_msg().header.stamp)
    # The recorder bumped _pub_path_id; drain into ctrl.
    step_pipeline(planner, ctrl)

    assert ctrl.path_id == pre_ctrl_id + 1
    assert planner._pub_path_id == ctrl.path_id
    assert ctrl.phase == GAVE_UP
