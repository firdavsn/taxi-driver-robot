#!/usr/bin/env python3
"""Smoke tests for hard_stop_hit in corridor_geom.py.

ROS-free; runnable from the repo root:

    PYTHONPATH=src/terminator python3 src/terminator/misc/brain_smoke/test_corridor_hardstop.py

Exits nonzero if any test fails.
"""
import sys
import numpy as np

from project.lowlevel.corridor_geom import hard_stop_hit


failures = []


def check(xL, yL, valid=None, **kwargs):
    xL = np.atleast_1d(np.array(xL, dtype=float))
    yL = np.atleast_1d(np.array(yL, dtype=float))
    valid = np.ones(len(xL), dtype=bool) if valid is None else np.array(valid, dtype=bool)
    defaults = dict(
        shape='hourglass', slow_start_m=0.14, halfwidth_m=0.14,
        waist_halfwidth_m=0.10, outer_halfwidth_m=0.14)
    defaults.update(kwargs)
    fwd_hit, rev_hit = hard_stop_hit(xL, yL, valid, **defaults)
    return bool(fwd_hit.any()), bool(rev_hit.any())


def test(name, got_fwd, got_rev, exp_fwd, exp_rev):
    ok = (got_fwd == exp_fwd) and (got_rev == exp_rev)
    tag = "  ok " if ok else "FAIL "
    print(f"{tag} [{name}] fwd_hit={got_fwd} rev_hit={got_rev} (expected fwd={exp_fwd} rev={exp_rev})")
    if not ok:
        failures.append(name)


# 1. Point in soft zone only (x > slow_start_m) — not hard-stopped
fwd, rev = check([0.30], [0.0])
test("1 axially outside hard stop", fwd, rev, False, False)

# 2. Point inside hard-stop hourglass fwd
fwd, rev = check([0.05], [0.0])
test("2 hourglass fwd hit", fwd, rev, True, False)

# 3. Axially inside but outside hourglass lateral width
fwd, rev = check([0.05], [0.20])
test("3 hourglass outside lateral", fwd, rev, False, False)

# 4. Point inside hard-stop ellipse fwd
fwd, rev = check([0.05], [0.0], shape='ellipse', halfwidth_m=0.14)
test("4 ellipse fwd hit", fwd, rev, True, False)

# 5. Point outside ellipse near edge — at x=0.13, y=0.10:
# (0.13/0.14)^2 + (0.10/0.14)^2 = 0.863 + 0.510 = 1.37 > 1 => outside
fwd, rev = check([0.13], [0.10], shape='ellipse', halfwidth_m=0.14)
test("5 ellipse outside near edge", fwd, rev, False, False)

# 6. Point inside hard-stop rectangle fwd
fwd, rev = check([0.05], [0.05], shape='rectangle', halfwidth_m=0.14)
test("6 rectangle fwd hit", fwd, rev, True, False)

# 7. Point outside hard-stop rectangle laterally
fwd, rev = check([0.05], [0.20], shape='rectangle', halfwidth_m=0.14)
test("7 rectangle outside lateral", fwd, rev, False, False)

# 8. Rev hard-stop — rev hit, fwd clear
fwd, rev = check([-0.05], [0.0])
test("8 rev hit", fwd, rev, False, True)

# 9. Point at exactly slow_start_m axially — boundary is exclusive (< not <=)
slow = 0.14
fwd, rev = check([slow], [0.0], slow_start_m=slow)
test("9 boundary exclusive", fwd, rev, False, False)

# 10. valid=False masks the point — always clear
fwd, rev = check([0.05], [0.0], valid=[False])
test("10 invalid point masked", fwd, rev, False, False)

# 11. Mixed: one inside, one outside — fwd_hit True
fwd, rev = check([0.05, 0.30], [0.0, 0.0])
test("11 mixed points fwd hit", fwd, rev, True, False)

# 12. Both fwd and rev points present — both hit
fwd, rev = check([0.05, -0.05], [0.0, 0.0])
test("12 both sides hit", fwd, rev, True, True)

print()
if failures:
    print(f"{len(failures)} test(s) FAILED: {failures}")
    sys.exit(1)
else:
    print("All tests passed.")
