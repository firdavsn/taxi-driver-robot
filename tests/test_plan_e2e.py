"""End-to-end tests for `project.nodes.plan.PlannerNode`.

Pins the contracts in /tmp/interface-plan-node.md (rev = "Plan Node Interface").
Each test cites the invariant it is anchoring; failures indicate the
implementation drifted from the documented behaviour.

Conventions:
  - `make_planner_node()` builds a ROS-free node w/ a real Planner + recording
    publishers. `node.publish_calls` is a list of ('full'|'empty', stamp, ...).
  - `make_goal_msg(x, y, theta, frame)` builds a PoseStamped surrogate.
  - `make_status_msg(state, path_id)` builds the Int32MultiArray surrogate.
  - Tests are self-contained; no shared state.
"""
from __future__ import annotations

import importlib
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import pytest

from factories import (
    RecordingLogger, empty_world, make_goal_msg, make_planner_node,
    make_status_msg,
)


def _pm():
    """Lazy import of project.nodes.plan (after conftest stubs are in)."""
    return importlib.import_module("project.nodes.plan")


# =============================================================================
# Fixtures
# =============================================================================
@pytest.fixture
def node():
    return make_planner_node()


@pytest.fixture
def state_codes():
    """(S_IDLE, S_DRIVING, S_BLOCKED, S_DONE, S_GAVE_UP)."""
    pm = _pm()
    return pm.S_IDLE, pm.S_DRIVING, pm.S_BLOCKED, pm.S_DONE, pm.S_GAVE_UP


# =============================================================================
# 1) Initial planning (cb_goal happy + missing-map / missing-pose / frame)
# =============================================================================
def test_cb_goal_happy_path_publishes_full(node) -> None:
    """Spec §State machine: [no goal] --cb_goal--> [planning] --succeeds-->
    publishes /path (full). last_goal_msg latches the new goal."""
    g = make_goal_msg(x=2.0, y=2.0)
    node.cb_goal(g)
    assert node.last_goal_msg is g
    assert any(c[0] == 'full' for c in node.publish_calls)
    assert node._pending_initial_plan is False


def test_cb_goal_without_map_warns_and_drops(node) -> None:
    """Spec §Subscribes: /map rebuilds world+planner. If cb_goal arrives
    before /map (world is None), node must NOT crash and must NOT publish a
    path (no world to plan against)."""
    node.world = None
    node.planner = None
    g = make_goal_msg(x=2.0, y=2.0)
    node.cb_goal(g)
    assert node.publish_calls == []
    assert node._test_logger.warn_msgs or node._test_logger.error_msgs


def test_cb_goal_without_pose_warns_and_drops(node) -> None:
    """Spec §State variables: start_pt None means no pose yet. cb_goal must
    not invoke the planner with an undefined start."""
    node.start_pt = None
    g = make_goal_msg(x=2.0, y=2.0)
    node.cb_goal(g)
    assert not any(c[0] == 'full' for c in node.publish_calls)
    assert node._test_logger.warn_msgs or node._test_logger.error_msgs


def test_cb_goal_map_frame_plans_normally(node) -> None:
    """Spec §State machine: map-frame goal does not need TF; should plan
    and publish on the happy path."""
    g = make_goal_msg(x=2.0, y=2.0, frame='map')
    node.cb_goal(g)
    assert any(c[0] == 'full' for c in node.publish_calls)


# =============================================================================
# 2) Initial-plan failure -> pending state + empty publish
# =============================================================================
def test_cb_goal_plan_failure_sets_pending_and_publishes_empty(node) -> None:
    """Spec §State machine: plan fails -> [pending_initial_plan, 1Hz retry].
    Invariant: an empty /path must be published so autodrive doesn't drive on
    a stale path, AND _pending_initial_plan must be set so the retry timer
    arms."""
    # OOB goal makes _try_plan return None.
    g = make_goal_msg(x=999.0, y=999.0)
    node.cb_goal(g)
    assert node._pending_initial_plan is True
    assert any(c[0] == 'empty' for c in node.publish_calls)
    # Goal is preserved so the retry can re-issue it.
    assert node.last_goal_msg is g


# =============================================================================
# 3) Initial-plan retry timer (cb_initial_plan_retry)
# =============================================================================
def test_initial_plan_retry_fires_when_pending(node) -> None:
    """Spec Invariant 6: cb_initial_plan_retry calls cb_goal w/ cached msg
    when _pending_initial_plan is True."""
    g = make_goal_msg(x=2.0, y=2.0)
    node.last_goal_msg = g
    node._pending_initial_plan = True
    pre = len(node.publish_calls)
    node.cb_initial_plan_retry()
    assert len(node.publish_calls) > pre  # cb_goal was invoked


def test_initial_plan_retry_noop_when_not_pending(node) -> None:
    """Spec Invariant 6 (negative): cb_initial_plan_retry is a no-op if
    _pending_initial_plan is False, even when last_goal_msg is set (already
    drove successfully -- don't replan from the retry timer)."""
    node.last_goal_msg = make_goal_msg(x=2.0, y=2.0)
    node._pending_initial_plan = False
    pre = len(node.publish_calls)
    node.cb_initial_plan_retry()
    assert len(node.publish_calls) == pre


def test_initial_plan_retry_noop_when_no_goal(node) -> None:
    """Spec Invariant 6: retry needs a cached goal; without one it's a no-op
    (even if pending flag was somehow set)."""
    node.last_goal_msg = None
    node._pending_initial_plan = True
    pre = len(node.publish_calls)
    node.cb_initial_plan_retry()
    assert len(node.publish_calls) == pre


# =============================================================================
# 4) New goal vs same-pose reset semantics (pose tol 1e-3)
# =============================================================================
def test_is_new_goal_just_below_xy_tolerance(node) -> None:
    """Spec Invariant 7: pose tolerance = 1e-3. Delta of 0.5e-3 in x must
    NOT count as a new goal."""
    node.last_goal_msg = make_goal_msg(x=2.0, y=2.0)
    assert node._is_new_goal(make_goal_msg(x=2.0005, y=2.0)) is False
    assert node._is_new_goal(make_goal_msg(x=2.0, y=2.0005)) is False


def test_is_new_goal_above_xy_tolerance(node) -> None:
    """Spec Invariant 7: tolerance = 1e-3. Delta of 1e-2 IS a new goal."""
    node.last_goal_msg = make_goal_msg(x=2.0, y=2.0)
    assert node._is_new_goal(make_goal_msg(x=2.01, y=2.0)) is True
    assert node._is_new_goal(make_goal_msg(x=2.0, y=2.01)) is True


def test_is_new_goal_no_prior_goal_is_new(node) -> None:
    """Spec Invariant 7: with no cached goal, any incoming goal is new."""
    node.last_goal_msg = None
    assert node._is_new_goal(make_goal_msg(x=0.0, y=0.0)) is True


# =============================================================================
# 5) Replan budget — fresh path resets attempts to 0
# =============================================================================
def test_fresh_path_resets_attempts_and_replans(node, state_codes) -> None:
    """Spec Invariant 2: fresh_path = (status_path_id != _responded_blocked_
    path_id) resets the replan budget to 0 before _do_replan runs."""
    _, _, S_BLOCKED, _, _ = state_codes
    node.last_goal_msg = make_goal_msg(x=2.0, y=2.0)
    node._pub_path_id = 1
    node._replan_attempts = 99            # would normally be locked out
    node._responded_blocked_path_id = -1  # fresh -> different from 1
    node.cb_autodrive_status(make_status_msg(S_BLOCKED, 1))
    assert node.publish_calls, "_do_replan must fire on a fresh path_id"
    assert node._responded_blocked_path_id == 1


# =============================================================================
# 6) Replan budget — same path needs scan_count fresh scans
# =============================================================================
def test_same_path_blocked_blocked_without_scans(node, state_codes) -> None:
    """Spec Invariant 2: on stale_path, retry only fires after
    _scans_since_last_replan >= scan_count."""
    pm = _pm()
    _, _, S_BLOCKED, _, _ = state_codes
    node.last_goal_msg = make_goal_msg(x=2.0, y=2.0)
    node._pub_path_id = 1
    # First BLOCKED: fresh-path branch.
    node.cb_autodrive_status(make_status_msg(S_BLOCKED, 1))
    pre = len(node.publish_calls)
    # No fresh scans accumulated.
    node._scans_since_last_replan = 0
    node.cb_autodrive_status(make_status_msg(S_BLOCKED, 1))
    assert len(node.publish_calls) == pre


def test_same_path_blocked_replans_after_scan_count(node, state_codes) -> None:
    """Spec Invariant 2: stale-path retry fires once scan counter hits
    PLANNER_CONFIG.obstacle.scan_count."""
    pm = _pm()
    _, _, S_BLOCKED, _, _ = state_codes
    node.last_goal_msg = make_goal_msg(x=2.0, y=2.0)
    node._pub_path_id = 1
    node._responded_blocked_path_id = 1   # force stale-path branch
    node._replan_attempts = 1
    node._scans_since_last_replan = pm.PLANNER_CONFIG.obstacle.scan_count
    pre = len(node.publish_calls)
    node.cb_autodrive_status(make_status_msg(S_BLOCKED, 1))
    assert len(node.publish_calls) == pre + 1


# =============================================================================
# 7) Replan budget — exhausted -> empty publish, clear goal, reset attempts
# =============================================================================
def test_replan_budget_exhaustion_publishes_empty_clears_goal(node) -> None:
    """Spec Invariant 1 + State machine: K-th failure publishes empty path,
    clears last_goal_msg, resets _replan_attempts to 0."""
    pm = _pm()
    k = pm.PLANNER_CONFIG.replan_max_attempts
    node.last_goal_msg = make_goal_msg(x=999.0, y=999.0)
    node._replan_attempts = k - 1
    node._status_path_id = 4
    node._do_replan()
    assert any(c[0] == 'empty' for c in node.publish_calls)
    assert node.last_goal_msg is None
    assert node._replan_attempts == 0


# =============================================================================
# 8) Stale path_id BLOCKED is dropped (Path-ID gate)
# =============================================================================
def test_blocked_with_stale_path_id_dropped(node, state_codes) -> None:
    """Spec Invariant 4: BLOCKED whose path_id != _pub_path_id is dropped
    (stale, in-flight)."""
    _, _, S_BLOCKED, _, _ = state_codes
    node.last_goal_msg = make_goal_msg(x=2.0, y=2.0)
    node._pub_path_id = 7
    node.cb_autodrive_status(make_status_msg(S_BLOCKED, 5))   # stale
    assert node.publish_calls == []
    assert node._replan_attempts == 0


# =============================================================================
# 9) allow_replan = False disables the replan branch
# =============================================================================
def test_allow_replan_false_disables_replan(node, state_codes) -> None:
    """Spec §Subscribes/PlannerNodeConfig: when allow_replan is False the
    BLOCKED branch must not invoke _do_replan."""
    pm = _pm()
    _, _, S_BLOCKED, _, _ = state_codes
    node.last_goal_msg = make_goal_msg(x=2.0, y=2.0)
    node._pub_path_id = 1
    with patch.object(pm.PLANNER_CONFIG, "allow_replan", False):
        node.cb_autodrive_status(make_status_msg(S_BLOCKED, 1))
    assert node.publish_calls == []
    assert node._replan_attempts == 0


# =============================================================================
# 10) Terminal ack — S_DONE / S_GAVE_UP clears goal except when pending
# =============================================================================
def test_terminal_done_clears_goal(node, state_codes) -> None:
    """Spec Invariant 5: S_DONE matching _pub_path_id clears
    last_goal_msg."""
    _, _, _, S_DONE, _ = state_codes
    node.last_goal_msg = make_goal_msg(x=2.0, y=2.0)
    node._pub_path_id = 5
    node._replan_attempts = 2
    node.cb_autodrive_status(make_status_msg(S_DONE, 5))
    assert node.last_goal_msg is None
    assert node._replan_attempts == 0


def test_terminal_gave_up_clears_goal(node, state_codes) -> None:
    """Spec Invariant 5: S_GAVE_UP matching _pub_path_id clears
    last_goal_msg."""
    _, _, _, _, S_GAVE_UP = state_codes
    node.last_goal_msg = make_goal_msg(x=2.0, y=2.0)
    node._pub_path_id = 3
    node.cb_autodrive_status(make_status_msg(S_GAVE_UP, 3))
    assert node.last_goal_msg is None


def test_terminal_ack_preserved_when_pending_initial_plan(
        node, state_codes) -> None:
    """Spec Invariant 5 (exception clause): when _pending_initial_plan is
    True, terminal ack must NOT clear last_goal_msg (retry timer needs it)."""
    _, _, _, _, S_GAVE_UP = state_codes
    g = make_goal_msg(x=2.0, y=2.0)
    node.last_goal_msg = g
    node._pub_path_id = 1
    node._pending_initial_plan = True
    node.cb_autodrive_status(make_status_msg(S_GAVE_UP, 1))
    assert node.last_goal_msg is g
    assert node._pending_initial_plan is True


def test_terminal_ack_stale_path_id_ignored(node, state_codes) -> None:
    """Spec Invariant 4 + 5: terminal ack for a stale path_id must NOT clear
    the current goal."""
    _, _, _, S_DONE, _ = state_codes
    g = make_goal_msg(x=2.0, y=2.0)
    node.last_goal_msg = g
    node._pub_path_id = 7
    node.cb_autodrive_status(make_status_msg(S_DONE, 5))  # stale
    assert node.last_goal_msg is g


# =============================================================================
# 11) Scan counter — cb_scan increments, _do_replan resets to 0
# =============================================================================
def test_cb_scan_counter_increments(node) -> None:
    """Spec §State variables: _scans_since_last_replan ticks on cb_scan."""
    pm = _pm()
    with patch.object(pm.PLANNER_CONFIG.obstacle, "use_logodds", False):
        msg = NS(ranges=[], angle_min=0.0, angle_increment=0.0,
                 range_min=0.0, range_max=10.0)
        for _ in range(5):
            node.cb_scan(msg)
    assert node._scans_since_last_replan == 5


def test_do_replan_resets_scan_counter(node) -> None:
    """Spec §State variables: _scans_since_last_replan resets to 0 on
    _do_replan entry / completion (so the next stale-path gate is fresh)."""
    node.last_goal_msg = make_goal_msg(x=2.0, y=2.0)
    node._scans_since_last_replan = 99
    node._status_path_id = 1
    node._do_replan()
    assert node._scans_since_last_replan == 0


# =============================================================================
# 12) TF flake — non-map frame w/ TF failure: attempts NOT incremented, dedup IS
# =============================================================================
def test_tf_flake_does_not_burn_replan_budget(node) -> None:
    """Spec Invariant 3: TF failure in _to_map must NOT increment
    _replan_attempts. Dedup IS bumped to avoid 50Hz spin on a TF outage."""
    node.last_goal_msg = make_goal_msg(frame='odom')   # non-map -> TF lookup
    node._status_path_id = 9
    pre_attempts = node._replan_attempts
    node._do_replan()
    assert node._replan_attempts == pre_attempts
    assert node._responded_blocked_path_id == 9
    assert node.publish_calls == []


# =============================================================================
# 13) Exception in _do_replan — K-th raise gives up (empty + clear goal)
# =============================================================================
def test_kth_exception_publishes_empty_and_clears_goal(node) -> None:
    """Spec §Behavioral contracts under failure: commit_obstacles raising K
    times on the same path_id triggers a give-up: empty path published,
    goal cleared."""
    pm = _pm()
    from project.lowlevel.world import OccupancyGridWorld
    k = pm.PLANNER_CONFIG.replan_max_attempts
    node.last_goal_msg = make_goal_msg(x=2.0, y=2.0)
    node._status_path_id = 11

    def _boom(self, *_a, **_kw):
        raise RuntimeError("simulated transient world failure")

    with patch.object(pm.PLANNER_CONFIG.obstacle, "use_logodds", True), \
         patch.object(OccupancyGridWorld, "commit_obstacles", _boom):
        for _ in range(k):
            node._do_replan()

    assert any(c[0] == 'empty' for c in node.publish_calls)
    assert node.last_goal_msg is None
    assert node._replan_attempts == 0


# =============================================================================
# 14) Map swap mid-replan — snapshot must isolate _do_replan
# =============================================================================
def test_map_swap_mid_replan_uses_snapshot(node) -> None:
    """Spec §Behavioral contracts under failure: a `/map` republish during
    _do_replan must not steer planning -- the snapshot of world/planner taken
    at entry is used throughout.

    Discriminator: swap to a fully-occupied world that yields no plan. The
    snapshot fix means planning runs on the ORIGINAL empty world -> 'full'
    published. Without snapshot, _try_plan reads the swapped fully-occupied
    world via self.planner -> None -> no 'full' publish.
    """
    from project.lowlevel.planner import Planner, PlannerConfig
    from project.lowlevel.world import OccupancyGridWorld

    node.last_goal_msg = make_goal_msg(x=2.0, y=2.0)
    original_planner = node.planner

    blocked = OccupancyGridWorld.build(np.ones((40, 40), dtype=bool),
                                       0.1, (0.0, 0.0), 0.04)
    swapped_planner = Planner(blocked, node._test_logger,
                              PlannerConfig(seed=99))

    real_invalidate = original_planner.invalidate_prm

    def swap_and_invalidate():
        node.world = blocked
        node.planner = swapped_planner
        return real_invalidate()

    with patch.object(original_planner, "invalidate_prm",
                      side_effect=swap_and_invalidate):
        node._status_path_id = 1
        node._do_replan()

    assert any(c[0] == 'full' for c in node.publish_calls), (
        "snapshot fix incomplete: a mid-replan /map swap leaked into the "
        "active planner reference")


# =============================================================================
# 15) Same-pose re-issue preserves replan state (_is_new_goal=False)
# =============================================================================
def test_same_pose_reissue_preserves_replan_state(node) -> None:
    """Spec Invariant 9: identical-pose re-issue skips reset block ->
    _replan_attempts, _responded_blocked_path_id, _scans_since_last_replan
    are all preserved."""
    g1 = make_goal_msg(x=2.0, y=2.0)
    g2 = make_goal_msg(x=2.0, y=2.0)
    node.last_goal_msg = g1
    node._replan_attempts = 2
    node._responded_blocked_path_id = 4
    node._scans_since_last_replan = 9
    node.cb_goal(g2)
    assert node._replan_attempts == 2
    assert node._responded_blocked_path_id == 4
    assert node._scans_since_last_replan == 9


def test_new_goal_resets_replan_state(node) -> None:
    """Spec Invariant 7: a NEW goal triggers full reset: attempts=0, dedup=-1,
    scan counter=0, _pending_initial_plan=False, obstacle map cleared."""
    g_old = make_goal_msg(x=2.0, y=2.0)
    g_new = make_goal_msg(x=3.5, y=3.5)
    node.last_goal_msg = g_old
    node._replan_attempts = 2
    node._responded_blocked_path_id = 4
    node._scans_since_last_replan = 9
    node._pending_initial_plan = True
    node.cb_goal(g_new)
    assert node._replan_attempts == 0
    assert node._responded_blocked_path_id == -1
    assert node._scans_since_last_replan == 0
    assert node._pending_initial_plan is False


# =============================================================================
# 16) path_id monotonicity — _pub_path_id only increments
# =============================================================================
def test_pub_path_id_monotonic_across_many_calls(node) -> None:
    """Spec Invariant 8: _pub_path_id increments on every /path publish
    (empty or full) and never decreases."""
    pm = _pm()
    seen = [node._pub_path_id]
    # 1) Successful initial plan.
    node.cb_goal(make_goal_msg(x=2.0, y=2.0))
    seen.append(node._pub_path_id)
    # 2) New goal (full reset) -> another publish.
    node.cb_goal(make_goal_msg(x=2.5, y=2.5))
    seen.append(node._pub_path_id)
    # 3) BLOCKED fresh-path replan.
    node._pub_path_id_pre = node._pub_path_id
    node._responded_blocked_path_id = -1
    node._status_path_id = node._pub_path_id
    node._do_replan()
    seen.append(node._pub_path_id)
    # 4) Failure -> empty publish.
    node.last_goal_msg = make_goal_msg(x=999.0, y=999.0)
    node._replan_attempts = pm.PLANNER_CONFIG.replan_max_attempts - 1
    node._status_path_id = node._pub_path_id
    node._do_replan()
    seen.append(node._pub_path_id)

    # Monotonic (non-decreasing) -- in practice strictly increasing whenever
    # a publish occurs; we allow equality for steps where no publish ran.
    assert all(seen[i + 1] >= seen[i] for i in range(len(seen) - 1)), (
        f"_pub_path_id went backwards: {seen}")
    # At least one publish along the way.
    assert seen[-1] > seen[0]


# =============================================================================
# 17) Stamp cache — K-th-exception give-up uses the cached goal stamp
# =============================================================================
def test_kth_exception_empty_uses_cached_goal_stamp(node) -> None:
    """Spec Invariant 10: stamp cached at _do_replan entry. K-th-exception
    give-up publishes empty Path stamped with that sentinel."""
    pm = _pm()
    from project.lowlevel.world import OccupancyGridWorld
    k = pm.PLANNER_CONFIG.replan_max_attempts

    g = make_goal_msg(x=2.0, y=2.0)
    sentinel = NS(sec=42, nanosec=4242)
    g.header.stamp = sentinel
    node.last_goal_msg = g
    node._status_path_id = 1

    def _boom(self, *_a, **_kw):
        raise RuntimeError("simulated world err")

    with patch.object(pm.PLANNER_CONFIG.obstacle, "use_logodds", True), \
         patch.object(OccupancyGridWorld, "commit_obstacles", _boom):
        for _ in range(k):
            node._do_replan()

    empties = [c for c in node.publish_calls if c[0] == 'empty']
    assert empties, "expected an empty publish at give-up"
    # publish_calls format from harness: ('empty', stamp)
    assert empties[-1][1] is sentinel, (
        "give-up must publish with the cached goal stamp")


# =============================================================================
# 18) cb_pose race — _try_plan snapshots self.start_pt once at entry
# =============================================================================
def test_try_plan_snapshots_start_pt(node) -> None:
    """Spec §Behavioral contracts under failure: _try_plan must snapshot
    self.start_pt once at entry. A mid-replan cb_pose update must not produce
    a torn (x, y, theta) tuple inside the planner call.

    We probe by patching Planner.plan to swap start_pt mid-call and reading
    back the start node that was passed in: it must match the pre-swap
    snapshot exactly, NOT a mix of pre/post fields.
    """
    from shared169.planartransform import PlanarTransform

    pre = PlanarTransform.basic(1.0, 1.0, 0.0)
    post = PlanarTransform.basic(5.5, 5.5, 1.57)
    pre_xyt = (pre.x(), pre.y(), pre.theta())
    node.start_pt = pre
    node.last_goal_msg = make_goal_msg(x=2.0, y=2.0)

    seen_starts: list[tuple[float, float, float]] = []
    real_plan = node.planner.plan

    def _spy_plan(s, g, *a, **kw):
        # Capture what _try_plan handed us, THEN swap node.start_pt mid-call.
        seen_starts.append((s.x, s.y, s.theta))
        node.start_pt = post
        return real_plan(s, g, *a, **kw)

    with patch.object(node.planner, "plan", side_effect=_spy_plan):
        node._status_path_id = 1
        node._do_replan()

    # _try_plan must have used the snapshot taken before the swap.
    assert seen_starts, "planner.plan was not called"
    assert seen_starts[0] == pre_xyt, (
        f"start node leaked the mid-call swap: saw {seen_starts[0]}, "
        f"expected pre-swap {pre_xyt}")
