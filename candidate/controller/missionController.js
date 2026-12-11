/**
 * PROJECT ATLAS — Level 1 Mission Controller (ATLAS-6R)
 *
 * Pipeline (nothing scenario-specific is hardcoded; every pose is read from the environment):
 *   1. PERCEIVE  — scan the environment: target object, destination, obstacles, workspace.
 *   2. PICK      — plan a collision-free path to a pre-grasp pose above the object, descend
 *                  vertically, close the gripper and verify with inspectGripper(). On
 *                  GRIPPER_SLIP_FAULT / failed grasp: open, back off, re-measure, retry (bounded).
 *   3. TRANSFER  — lift vertically, then plan a swept-collision-free path (arm + gripper + carried
 *                  box) to a pre-place pose above Station B using the generic lattice planner.
 *   4. PLACE     — correct for the measured box-in-gripper offset (held readings are noise-free),
 *                  descend so the box bottom is a few mm above the platform, release, verify.
 *   5. RETREAT   — lift the empty gripper clear of the box.
 *
 * Every move is pre-checked with checkCollision and executed with moveJoints along the same
 * joint-space segment, so executed motion matches what was verified.
 */

import { planJointPath } from '../strategies/planner.js';
import { ikFree, segmentFree, tcpOf, wrapPeriod, makeDurationModel } from '../strategies/motion.js';

// Level 2 tuned defaults. Level 1 values in brackets — see candidate/experiments/OPTIMIZATION_NOTES.md.
const DEFAULT_CFG = {
  transitSpeed: 1.0, // speedScale hard limit is 1.0 (packages/robot-model/index.js timing.maxSpeedScale)
  approachSpeed: 1.0, // vertical approach / lift / release moves [L1: 0.6]
  approachClearance: [0.04, 0.06, 0.09, 0.12], // pre-grasp / pre-place heights above grasp / release point [L1: 0.12, 0.09, 0.06]
  releaseGap: 0.006, // box bottom above platform at release (limit 45 mm)
  retreat: false, // lift the empty gripper after release (optional; not a mission criterion) [L1: true]
  retreatHeight: 0.1,
  optimizeApproach: true, // plan every clearance candidate and keep the fastest [L1: false = first feasible]
  timeAwarePlanner: true, // plan with the simulator's exact trapezoidal move-time model [L1: false]
  planningMargins: [0.015, 0.008, 0.0], // safety margin for planned transfers, relaxed only if no path exists
  goalConnectRadius: 0.55, // m: planner tries direct goal hops only from lattice nodes this close (compute vs path quality)
  heuristicWeight: 1.0, // weighted A* (>1 trades a little path optimality for much less planning compute)
  maxGraspAttempts: 3,
};

export async function runMission(tools, context = {}) {
  const log = [];
  const say = (msg) => {
    log.push(msg);
    console.log(`[ATLAS] ${msg}`);
  };

  // ---------------------------------------------------------------- 1. PERCEIVE
  // context.config lets benchmarks / experiments override tuning without editing code.
  const CFG = { ...DEFAULT_CFG, ...(context.config || {}) };
  const specRaw = typeof tools.getRobotSpec === 'function' ? tools.getRobotSpec() : null;
  const spec = specRaw && specRaw.data ? specRaw.data : specRaw;
  const duration = spec && spec.joints ? makeDurationModel(spec) : null;
  const planCost = CFG.timeAwarePlanner && duration ? (a, b) => duration(a, b, CFG.transitSpeed) : undefined;

  const env = tools.scanEnvironment().data;
  const dest = env.destination;
  const targetId = dest.targetObjectId;
  const ws = env.workspace;
  say(`Scenario ${env.scenarioId}: target ${targetId}, ${env.obstacles.length} obstacle(s), destination ${dest.id}.`);

  const readObject = () => {
    const r = tools.getObjectPose(targetId);
    if (!r.ok) throw new Error(`Cannot read ${targetId}: ${r.message}`);
    return r.data;
  };

  // The module is square in XY, so any yaw +/- 90 deg grips it identically:
  // pick the equivalent yaw closest to 0 to keep the wrist (J6) near its centre.
  const obj0 = readObject();
  const isSquare = Math.abs(obj0.size[0] - obj0.size[1]) < 1e-6;
  const graspYaw = wrapPeriod(obj0.yaw, isSquare ? Math.PI / 2 : Math.PI);

  const execJoints = (q, speed, label) => {
    const cur = tools.getJointPositions().data;
    if (cur.every((v, i) => Math.abs(v - q[i]) < 1e-9)) return; // already there: a no-op move still costs 0.15 s
    const r = tools.moveJoints(q, { speedScale: speed });
    if (!r.ok) throw new Error(`${label}: moveJoints failed (${r.code}) ${r.message}`);
  };

  const moveTime = (a, b, speed) => (duration ? duration(a, b, speed) : 0);

  /**
   * Plan how to reach a point `base` (grasp or release pose) from where the arm is now:
   * a planned collision-free path to an "above" pose, then a short vertical move down.
   * Every candidate clearance in CFG.approachClearance is checked; with optimizeApproach the
   * candidate with the lowest predicted cycle time wins, otherwise the first feasible one (L1 behaviour).
   * `verticalMoves` = how many times the vertical segment is travelled (2 for pick: down + lift).
   */
  const planApproach = (base, yaw, verticalMoves, label) => {
    const startQ = tools.getJointPositions().data;
    let best = null;
    let lastReason = 'no candidate clearance';
    let margins = CFG.planningMargins;
    for (const c of CFG.approachClearance) {
      const above = [base[0], base[1], base[2] + c];
      const a = ikFree(tools, above, yaw, startQ);
      if (!a.q) { lastReason = a.reason; continue; }
      const b = ikFree(tools, base, yaw, a.q);
      if (!b.q) { lastReason = b.reason; continue; }
      if (!segmentFree(tools, a.q, b.q, 0)) { lastReason = 'vertical segment blocked'; continue; }
      // Prune: even a single direct move can't beat the best candidate found so far.
      const lowerBound = moveTime(startQ, a.q, CFG.transitSpeed) + verticalMoves * moveTime(a.q, b.q, CFG.approachSpeed);
      if (best && lowerBound >= best.predictedTime) continue;
      const plan = planJointPath(tools, startQ, a.q, yaw, { workspace: ws, startTcp: tcpOf(tools, startQ), goalTcp: above, cost: planCost, margins, heuristicWeight: CFG.heuristicWeight, goalConnectRadius: CFG.goalConnectRadius });
      if (!plan.ok) { lastReason = plan.message; continue; }
      // Later candidates start at the margin that actually worked (avoids re-exhausting stricter searches).
      margins = CFG.planningMargins.filter((m) => m <= plan.stats.margin);
      let t = 0;
      let prev = startQ;
      for (const q of plan.path) { t += moveTime(prev, q, CFG.transitSpeed); prev = q; }
      t += verticalMoves * moveTime(a.q, b.q, CFG.approachSpeed);
      const cand = { clearance: c, above, aboveQ: a.q, baseQ: b.q, plan, predictedTime: t };
      if (!best || t < best.predictedTime) best = cand;
      if (!CFG.optimizeApproach) break;
    }
    if (!best) throw new Error(`${label}: ${fmt(base)} is infeasible — ${lastReason}.`);
    const pts = [tcpOf(tools, startQ), ...best.plan.path.map((q) => tcpOf(tools, q)), tcpOf(tools, best.baseQ)].filter(Boolean);
    tools.setPlannedPath(pts);
    say(`${label}: clearance ${best.clearance} m, ${best.plan.path.length} move(s) via ${best.plan.stats.method} (margin ${best.plan.stats.margin} m), predicted ${best.predictedTime.toFixed(2)} s.`);
    return best;
  };

  const followPlan = (approach, label) => {
    for (const q of approach.plan.path) execJoints(q, CFG.transitSpeed, label);
  };

  try {
    // -------------------------------------------------------------- 2. PICK (with retry)
    let grasped = false;
    let approach = null;
    for (let attempt = 1; attempt <= CFG.maxGraspAttempts && !grasped; attempt++) {
      if (!approach) {
        const obj = readObject(); // (re-)measure; bounded sensor noise is a fixed offset per object
        const graspPt = [obj.position[0], obj.position[1], obj.position[2]]; // TCP at box centre
        say(`Grasp attempt ${attempt}: object measured at ${fmt(obj.position)}, yaw ${obj.yaw.toFixed(3)} rad.`);
        approach = planApproach(graspPt, graspYaw, 2, 'Move to pre-grasp');
        followPlan(approach, 'Move to pre-grasp');
        execJoints(approach.baseQ, CFG.approachSpeed, 'Descend to grasp');
      } else {
        say(`Grasp attempt ${attempt}: retrying in place.`);
      }

      const close = tools.closeGripper();
      const g = tools.inspectGripper().data;
      if (close.ok && g.holdingObjectId === targetId) {
        grasped = true;
        say(`Grasped ${targetId} (quality ${g.graspQuality}).`);
      } else if (close.code === 'GRIPPER_SLIP_FAULT') {
        // REC-06: the object was inside the envelope; the jaws slipped. Open and re-close in place.
        say(`GRIPPER_SLIP_FAULT on attempt ${attempt}: opening jaws and re-closing in place (object is within the envelope).`);
        tools.openGripper();
      } else {
        // Genuine miss (e.g. OBJECT_NOT_IN_RANGE): back off, re-measure, re-approach.
        say(`Grasp failed: ${close.code} — ${close.message || 'gripper not holding target'}. Backing off to re-measure.`);
        tools.openGripper();
        execJoints(approach.aboveQ, CFG.approachSpeed, 'Back off');
        approach = null;
      }
    }
    if (!grasped) throw new Error(`Could not grasp ${targetId} after ${CFG.maxGraspAttempts} attempts.`);
    execJoints(approach.aboveQ, CFG.approachSpeed, 'Lift');

    // -------------------------------------------------------------- 3. TRANSFER
    // Held-object readings are noise-free: measure exactly where the box sits relative to the TCP.
    const tcpNow = tools.getEndEffectorPose().data.position;
    const held = readObject().position;
    const offset = [held[0] - tcpNow[0], held[1] - tcpNow[1], held[2] - tcpNow[2]];
    say(`Box offset in gripper: ${fmt(offset.map((v) => v * 1000))} mm.`);

    const halfH = obj0.size[2] / 2;
    const surfaceZ = dest.surfaceZ ?? dest.position[2] - halfH;
    const releaseCentreZ = surfaceZ + halfH + CFG.releaseGap;
    const releaseTcp = [dest.position[0] - offset[0], dest.position[1] - offset[1], releaseCentreZ - offset[2]];
    const place = planApproach(releaseTcp, graspYaw, 1, 'Transfer to pre-place');
    followPlan(place, 'Transfer to pre-place');

    // -------------------------------------------------------------- 4. PLACE
    execJoints(place.baseQ, CFG.approachSpeed, 'Descend to release');
    const rel = tools.openGripper();
    if (!rel.ok) throw new Error(`Release failed: ${rel.code} ${rel.message}`);
    say(`Released ${targetId} at ${fmt(rel.data.position)}.`);

    // -------------------------------------------------------------- 5. RETREAT
    if (CFG.retreat) {
      const r = ikFree(tools, [releaseTcp[0], releaseTcp[1], releaseTcp[2] + CFG.retreatHeight], graspYaw, place.baseQ);
      if (r.q && segmentFree(tools, place.baseQ, r.q, 0)) execJoints(r.q, CFG.transitSpeed, 'Retreat');
    }
  } catch (err) {
    say(`ABORTED: ${err.message}`);
  }

  const status = tools.getMissionStatus().data;
  say(`Mission ${status.success ? 'SUCCESS' : 'FAILED'}: ${status.reason} placement error XY=${(status.placementError?.xy * 1000).toFixed(1)} mm.`);

  return {
    controller: 'atlas-lattice-astar-v1',
    scenarioId: env.scenarioId,
    seed: context.seed ?? env.seed,
    success: status.success,
    placementError: status.placementError,
    log,
    missionStatus: status,
  };
}

function fmt(v) {
  return `[${v.map((x) => Number(x).toFixed(3)).join(', ')}]`;
}

export default runMission;
