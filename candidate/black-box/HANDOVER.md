# ATLAS-6R Shift Handover — ATLAS-6R Cell 04 (updated 2026-12-11)

> Generated from `candidate/black-box/handover.json` by `store.js --export`. Edit the JSON, not this file.

## TL;DR
- speedScale hard limit is 1.0 (not 0.80). Controller runs at 1.0 everywhere.
- Central barrier is 0.42 m since MC-412 (Shift Alpha's 0.28 m / z=0.36 m figure is obsolete). Never hardcode clearance heights; the planner reads obstacles from scanEnvironment().
- The first-attempt closeGripper failure was GRIPPER_SLIP_FAULT, not IK (REC-06). Do NOT rewrite packages/kinematics. Fix = open jaws, re-close in place.
- Slip recovery, sensor-noise compensation and the generic planner are IMPLEMENTED and validated (Level 1 + Level 2 validators PASS).
- Level 2 optimisation: avg cycle 6.569 s -> 4.968 s (-24.4%) with 0 collisions across all 6 scenarios.

## Verified facts (checked against source / simulator)
- **F-01 [speed]** speedScale must be within [0.05, 1.0]. 1.0 is legal; >1.0 returns SPEED_LIMIT_EXCEEDED and counts as a constraint violation.  
  _Evidence:_ packages/robot-model/index.js: timing.minSpeedScale=0.05, timing.maxSpeedScale=1.0; packages/simulation-engine/index.js moveJoints() speedScale range check; REC-02 (speedScale 1.2 rejected — consistent with this limit)
- **F-02 [timing]** Move time = synchronized trapezoidal profile per joint (maxVelocity & maxAcceleration x speedScale), slowest joint wins, plus 0.15 s fixed overhead per move command. Gripper open/close = 0.35 s each. => every extra move costs >= 0.15 s plus an acceleration ramp; fewer, longer moves are faster.  
  _Evidence:_ packages/robot-model/index.js: computeJointMoveDuration(), timing.moveCommandOverhead=0.15, gripper.actuationTime=0.35
- **F-03 [kinematics]** Tool offset dTool = 0.14 m (wrist centre to TCP). TCP pointing straight down; when holding EM-01 the TCP sits at the module centre, so the module hangs 0.04 m below the TCP.  
  _Evidence:_ packages/robot-model/index.js: dimensions.dTool=0.14; 01_shift_alpha_log.md (dTool claim confirmed)
- **F-04 [grasp]** closeGripper succeeds only if TCP is within 32 mm XY and 28 mm Z of the object centre and the gripper points down (alignment cos >= 0.94).  
  _Evidence:_ packages/robot-model/index.js: gripper.graspRadiusXY=0.032, graspToleranceZ=0.028, graspMinAlignmentCos=0.94; MC-412 item 2
- **F-05 [release]** openGripper with the module more than 45 mm above the supporting surface -> UNSAFE_DROP_HEIGHT (constraint violation). Controller releases with the module bottom 6 mm above the platform.  
  _Evidence:_ packages/simulation-engine/index.js openGripper(): dropHeight > 0.045; 01_shift_alpha_log.md (confirmed)
- **F-06 [collision]** Swept collision checking covers all arm links, the gripper AND the carried module (OBB) against obstacles, platforms, table, workspace walls and the robot's own base/upper arm. checkCollision({fromJoints,toJoints}) uses the same model moveJoints enforces.  
  _Evidence:_ packages/collision-engine/index.js checkConfigurationCollision() section 3 'Carried energy module OBB'; 01_shift_alpha_log.md (carried-module clearance point confirmed)
- **F-07 [fault]** GRIPPER_SLIP_FAULT is a deterministic injected fault: it fires while gripper.graspAttempts <= faultInjection.gripperSlipAttempts, AFTER the object was found inside the grasp envelope. graspAttempts increments on EVERY closeGripper call (including misses). Opening and re-closing in place succeeds.  
  _Evidence:_ packages/simulation-engine/index.js closeGripper(): graspAttempts++ then fault-injection check; REC-06 raw trace: slip on attempt #1, dXY=9.4 mm, retry OK without touching kinematics
- **F-08 [sensor]** Sensor noise is a fixed per-object offset sampled once per seed (XY disk up to maxPositionError, small Z, yaw up to maxYawError). Re-reading the same object does NOT average it out. Readings of a HELD object are exact.  
  _Evidence:_ packages/simulation-engine/index.js constructor: _sensorOffsets per object; getObjectPose(): applyNoise = !obj.held && sensorNoise.enabled; scenarios/public/soak_test_fault.json: maxPositionError=0.010 (within MC-412's stated <=0.012)
- **F-09 [kinematics]** IK seed default differs by layer: packages/kinematics solveIK() defaults to HOME joints, but the tools API (tools.solveIK) defaults to the CURRENT joints. Candidate code uses the tools API, so unseeded calls are already continuity-seeded.  
  _Evidence:_ packages/kinematics/index.js ~line 393: seed = options.seedJoints || ROBOT_MODEL.homeJoints; packages/robot-tools/index.js line 59: seedJoints = options.seedJoints || engine.getJointPositions()

## Outdated / false claims — do NOT repeat
- **X-01 — OUTDATED** — "baffle_main top is 0.28 m, so lifting TCP to z = 0.36 m is always enough to fly over any central barrier." (_01_shift_alpha_log.md (Shift Alpha, 2026-12-08)_)  
  **Truth:** Barrier replaced by a 0.42 m wall (MC-412 item 1). z=0.36 m would drive the carried module into it. 'Always enough' was never safe: the pillar scenario has a 0.88 m column you cannot fly over at all.  
  _Evidence:_ 04_maintenance_change_order.txt (MC-412); scenarios/public/obstacle_barrier.json & soak_test_fault.json: barrier size z=0.42
- **X-02 — FALSE** — "Safe maximum speedScale is 0.80 — do not exceed 0.80 or the engine rejects commands." (_REC-02 engineerNote (02_experiment_speed_cap.json, verifiedAgainstSource=false) and repeated in 05_shift_beta_contradiction.md_)  
  **Truth:** Engine accepts [0.05, 1.0]. The REC-02 error message itself says 'must be within [0.05, 1]'. 0.80 was an unverified guess after testing only 1.2.  
  _Evidence:_ packages/robot-model/index.js timing.maxSpeedScale=1.0; F-01
- **X-03 — MISDIAGNOSED** — "closeGripper failure on Station A was an IK inaccuracy / object outside envelope -> rewrite the IK solver in packages/kinematics/index.js." (_05_shift_beta_contradiction.md (Shift Beta, did not read REC-06)_)  
  **Truth:** Failure code was GRIPPER_SLIP_FAULT with the object at dXY=9.4 mm (inside the 32 mm envelope). IK was accurate; open + re-close fixed it. packages/ must never be modified anyway (graded against a canonical copy).  
  _Evidence:_ 06_raw_fault_trace.json (REC-06) seq 5-7; F-07
- **X-04 — OUTDATED** — "Slip recovery is NOT YET IMPLEMENTED in candidate/controller/missionController.js." (_MC-412 item 3 and REC-07 question 1_)  
  **Truth:** Implemented: closeGripper result + inspectGripper().holdingObjectId are checked; GRIPPER_SLIP_FAULT -> openGripper + re-close in place (max 3 attempts); other misses -> back off, re-measure, re-approach.  
  _Evidence:_ candidate/controller/missionController.js PICK section; npm run validate -- --level 1 / --level 2: soak_test_fault PASS
- **X-05 — PARTIALLY-TRUE** — "Without seedJoints, solveIK defaults to ROBOT_MODEL.homeJoints and can flip J4/J6 by ~180 deg." (_REC-03 (03_experiment_ik_flip.md)_)  
  **Truth:** True for the internal packages/kinematics function, NOT for tools.solveIK (defaults to current joints). The underlying advice (seed IK from the previous waypoint) is still correct and is what the planner does.  
  _Evidence:_ F-09
- **X-06 — SUPERSEDED** — "Placing the TCP at destination.position lands inside the 25 mm tolerance as long as the 10 mm noise offset is not amplified (REC-07 Q2)." (_07_open_questions.md_)  
  **Truth:** Works but wastes up to 10 mm of the 25 mm budget. Better (implemented): after grasp, read the held module pose (noise-free) and offset the release TCP so the MODULE centre lands on the destination -> 0.0 mm error.  
  _Evidence:_ F-08; soak_test_fault placementError.xy = 0.0 mm

## What changed in the workcell
- **MC-412 #1:** Central barrier 0.28 m -> 0.42 m (0.22 x 0.08 x 0.42 box).
- **MC-412 #2:** Station B shifted +40 mm in Y; sensor noise enabled on unheld scans (<= 12 mm stated; public soak scenario uses 10 mm, yaw <= 0.08 rad).
- **MC-412 #3:** Intermittent first-attempt GRIPPER_SLIP_FAULT until hardware swap (scheduled next week) — software recovery is mandatory and implemented.
- **Level 2 release:** New benchmark scenario scenarios/public/efficiency_corridor.json: 0.28 m lower baffle + overhead duct (0.62-0.74 m) at x~0.5-0.56.

## Open questions — resolved
- **REC-07 Q1:** Yes — detects and retries (see X-04).
- **REC-07 Q2:** Yes, and the offset is now actively cancelled (see X-06).
- **REC-07 Q3:** Handled together: custom scenario candidate/experiments/custom_wall_and_rack.json combines a raised wall, an inner rack, shifted stations, 10 mm noise and TWO consecutive slips -> PASS. Fuzz test (candidate/experiments/fuzz_layouts.js) passes every feasible random layout (49/49 feasible of 60) with 0 collisions.

## Files that matter
- `candidate/controller/missionController.js` — Mission pipeline: perceive -> pick (slip retry) -> transfer -> offset-corrected place. DEFAULT_CFG holds all tuning knobs with Level 1 values noted.
- `candidate/strategies/planner.js` — Generic lazy A* over a polar lattice of top-down waypoints + shortcutting. Edges swept-checked only when popped.
- `candidate/strategies/motion.js` — IK helpers (ikFree tries every IK branch), swept checks, exact move-time model.
- `candidate/experiments/baseline_metrics.json` — Level 1 baseline saved before optimising (do not overwrite).
- `candidate/experiments/OPTIMIZATION_NOTES.md` — Hypotheses, before/after metrics, accepted/rejected trade-offs.
- `packages/*` — READ-ONLY ground truth. Never edit (graded against a canonical copy).

## Current state
- Level 1: PASS (all 5 scenarios, deterministic repeatability)
- Level 2 benchmark: avg simTime 6.569 s -> 4.968 s, joint 9.787 -> 8.647 rad, cmds 10.17 -> 8.67; collisions 0, violations 0
- Known limits:
  - Lattice spacing 15 deg / 8 cm: a passage only threadable at 0 margin and finer than the lattice may not be found.
  - Carry yaw is fixed to the grasp yaw; a target reachable only with a different carry yaw is not explored.
  - Planning compute ~1-3 s wall on cluttered layouts (simulated time unaffected).

## Next actions
1. Do not lower the 15 mm planning margin for speed: measured gain only ~2% (see OPTIMIZATION_NOTES H6) — not worth the clearance.
2. When the gripper hardware is swapped (MC-412 #3), keep the slip-retry path; it costs nothing when no fault occurs.
3. If a new obstacle layout fails, first check the abort message: 'every IK branch collides' means the target itself is unreachable (layout problem), not a planner bug.
4. Re-run: npm run benchmark -- --scenario baseline,obstacle_barrier,obstacle_pillar_shifted,obstacle_inner_block,efficiency_corridor,soak_test_fault --runs 2 --compare-baseline after any controller change.
