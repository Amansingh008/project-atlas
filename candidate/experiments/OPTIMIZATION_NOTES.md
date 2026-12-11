# Level 2 — Optimisation Notes

All numbers: `npm run benchmark -- --scenario baseline,obstacle_barrier,obstacle_pillar_shifted,obstacle_inner_block,efficiency_corridor,soak_test_fault --runs 2` (12 runs, seeds 100–101), averaged. Each hypothesis was run as a controlled experiment by overriding one `DEFAULT_CFG` knob through `context.config`, on top of the previous accepted step.

## Baseline (saved before any change → `baseline_metrics.json`)
| simTime | joint (rad) | path (m) | cmds | pass | collisions |
|---|---|---|---|---|---|
| **6.569 s** | 9.787 | 1.982 | 10.17 | 12/12 | 0 |

## Diagnosis
Per-command breakdown (`getExecutionLogs()`, efficiency_corridor): the time model in `packages/robot-model/index.js → computeJointMoveDuration()` charges **0.15 s overhead + a trapezoidal acceleration ramp on every move**. A 12 cm vertical hop at speedScale 0.6 cost 0.68 s. Four vertical moves plus an optional retreat were ~40% of the cycle; long transfers were comparatively cheap. **Bottleneck = number and speed of short moves, not path length.**

## Experiments
| # | Hypothesis | Change | avg simTime | Δ vs prev | Decision |
|---|---|---|---|---|---|
| H0 | Slip retry wastes a lift + re-approach; REC-06 shows re-closing in place works | On `GRIPPER_SLIP_FAULT` open + re-close in place (genuine misses still back off and re-measure) | 6.313 s | soak 8.27 → 6.73 s | ✅ accept |
| H1 | Vertical moves at 0.6 are needlessly slow (sim is kinematic; 1.0 is legal, F-01) | `approachSpeed` 0.6 → 1.0 | 5.948 s | −5.8% | ✅ accept |
| H2 | Planner cost ignores accel/overhead, so it prefers many short edges | Edge cost = exact simulator duration model (`makeDurationModel`) | 5.948 s | 0% time, joint −1% | ✅ accept (cost now matches the clock) |
| H3 | Post-release retreat is not a mission criterion | `retreat` off | 5.415 s | −9.0% | ✅ accept (trade-off below) |
| H4 | 12 cm pre-grasp/pre-place hover is more than needed | Fixed lower hover (4–6 cm) | 5.50–5.67 s | mixed: inner_block **worse** 5.06 → 7.10 s | ❌ reject as fixed value |
| H5 | Best hover height depends on the layout | Plan every hover candidate [4, 6, 9, 12 cm], keep the lowest predicted time | **5.021 s** | −7.3% | ✅ accept (3 cm min gave 4.948 s; kept 4 cm for noise margin) |
| H6 | 15 mm planning margin forces detours | margin 15 → 8 / 3 mm | 4.868 / 4.852 s | only −2% | ❌ **reject**: not worth the clearance |
| C1 | Planning compute: inner_block took 16.8 s wall (evaluator timeout risk) | Skip impossible margins (start/goal inside margin), lazy A* edges, plain IK on lattice nodes, goal hops only from nodes ≤ 0.55 m away | **4.968 s** | compute 16.8 s → ~1.2 s | ✅ accept (also slightly better paths) |

## Result
| | simTime | joint | path | cmds | pass | collisions / violations |
|---|---|---|---|---|---|---|
| Level 1 baseline | 6.569 s | 9.787 rad | 1.982 m | 10.17 | 12/12 | 0 / 0 |
| **Level 2 final** | **4.968 s** | **8.647 rad** | **1.680 m** | **8.67** | **12/12** | **0 / 0** |
| Improvement | **−24.4%** | −11.7% | −15.3% | −14.8% | — | — |

Per scenario (s): baseline 5.40 → 4.05 · barrier 6.02 → 4.58 · pillar 7.06 → 5.74 · inner_block 5.98 → 5.06 · corridor 6.70 → 5.06 · soak 8.26 → 5.30.

Regression: Level 1 validator still PASS; 4 custom scenarios behave as before (3 pass faster, the infeasible one aborts with 0 collisions); fuzz test still solves every feasible layout (49/60, 0 collisions) and runs 2.5× faster (38 s → 15 s).

## Trade-offs accepted
1. **Lower hover (≥ 4 cm instead of 12 cm):** the gripper moves sideways closer to the top of the module before descending. Safe here because every segment is swept-checked against true geometry, and 4 cm (not the faster 3 cm) leaves headroom over the 10 mm sensor error.
2. **No retreat after release:** the open gripper is left around the placed module. That's fine in simulation, but on a real cell the next motion must lift before moving sideways.
3. **Full speed everywhere (speedScale 1.0):** legal (F-01), but on real hardware slower approach speeds near contact reduce impact if perception is wrong.
4. **Kept** the 15 mm planning margin (H6 rejected). Transfer segments re-checked at a 10 mm margin show no contact; the only near-contacts are the intended ones (module resting on Station A at pick-up, 6 mm above Station B at release).
