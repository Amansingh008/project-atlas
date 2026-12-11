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
import { ikFree, segmentFree, tcpOf, wrapPeriod } from '../strategies/motion.js';

const CFG = {
  transitSpeed: 1.0, // speedScale must stay <= 1.0
  approachSpeed: 0.6, // slower for the final vertical approach / release
  approachClearance: [0.12, 0.09, 0.06], // pre-grasp / pre-place TCP height above the grasp / release point (tried in order)
  releaseGap: 0.006, // box bottom this far above the platform when released (limit 45 mm)
  retreatHeight: 0.1, // lift after release
  maxGraspAttempts: 3,
};

export async function runMission(tools, context = {}) {
  const log = [];
  const say = (msg) => {
    log.push(msg);
    console.log(`[ATLAS] ${msg}`);
  };

  // ---------------------------------------------------------------- 1. PERCEIVE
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

  // Helper: plan + execute a collision-free move to a TCP pose.
  const goTo = (position, yaw, label) => {
    const startQ = tools.getJointPositions().data;
    // Feasibility first: if no IK branch at the target is collision-free, no planner can help.
    const { q: goalQ, reason } = ikFree(tools, position, yaw, startQ);
    if (!goalQ) throw new Error(`${label}: target ${fmt(position)} is infeasible — ${reason}.`);
    const plan = planJointPath(tools, startQ, goalQ, yaw, {
      workspace: ws,
      startTcp: tcpOf(tools, startQ),
    });
    if (!plan.ok) throw new Error(`${label}: ${plan.message}`);
    const pts = [tcpOf(tools, startQ), ...plan.path.map((q) => tcpOf(tools, q))].filter(Boolean);
    tools.setPlannedPath(pts);
    say(`${label}: ${plan.path.length} move(s) via ${plan.stats.method} (margin ${plan.stats.margin} m, ${plan.stats.collisionChecks} swept checks).`);
    for (const q of plan.path) execJoints(q, CFG.transitSpeed, label);
  };

  // Helper: short straight-down / straight-up move, pre-checked.
  const verticalTo = (position, yaw, speed, label) => {
    const startQ = tools.getJointPositions().data;
    const { q, reason } = ikFree(tools, position, yaw, startQ);
    if (!q) throw new Error(`${label}: ${fmt(position)} infeasible — ${reason}.`);
    if (!segmentFree(tools, startQ, q, 0)) throw new Error(`${label}: vertical segment blocked.`);
    execJoints(q, speed, label);
  };

  const execJoints = (q, speed, label) => {
    const r = tools.moveJoints(q, { speedScale: speed });
    if (!r.ok) throw new Error(`${label}: moveJoints failed (${r.code}) ${r.message}`);
  };

  // Choose the highest approach clearance whose vertical segment is reachable and clear.
  const pickApproach = (base, yaw) => {
    for (const c of CFG.approachClearance) {
      const above = [base[0], base[1], base[2] + c];
      const qa = ikFree(tools, above, yaw).q;
      const qb = qa && ikFree(tools, base, yaw, qa).q;
      if (qa && qb && segmentFree(tools, qa, qb, 0)) return above;
    }
    return [base[0], base[1], base[2] + CFG.approachClearance[CFG.approachClearance.length - 1]];
  };

  try {
    // -------------------------------------------------------------- 2. PICK (with retry)
    let grasped = false;
    for (let attempt = 1; attempt <= CFG.maxGraspAttempts && !grasped; attempt++) {
      const obj = readObject(); // re-measure each attempt (bounded sensor noise is a fixed offset per object)
      const graspPt = [obj.position[0], obj.position[1], obj.position[2]]; // TCP at box centre
      const above = pickApproach(graspPt, graspYaw);
      say(`Grasp attempt ${attempt}: object measured at ${fmt(obj.position)}, yaw ${obj.yaw.toFixed(3)} rad.`);

      goTo(above, graspYaw, 'Move to pre-grasp');
      verticalTo(graspPt, graspYaw, CFG.approachSpeed, 'Descend to grasp');

      const close = tools.closeGripper();
      const g = tools.inspectGripper().data;
      if (close.ok && g.holdingObjectId === targetId) {
        grasped = true;
        say(`Grasped ${targetId} (quality ${g.graspQuality}).`);
      } else {
        say(`Grasp failed: ${close.code} — ${close.message || 'gripper not holding target'}. Opening and retrying.`);
        tools.openGripper();
      }
      verticalTo(above, graspYaw, CFG.approachSpeed, 'Lift');
    }
    if (!grasped) throw new Error(`Could not grasp ${targetId} after ${CFG.maxGraspAttempts} attempts.`);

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
    const abovePlace = pickApproach(releaseTcp, graspYaw);

    goTo(abovePlace, graspYaw, 'Transfer to pre-place');

    // -------------------------------------------------------------- 4. PLACE
    verticalTo(releaseTcp, graspYaw, CFG.approachSpeed, 'Descend to release');
    const rel = tools.openGripper();
    if (!rel.ok) throw new Error(`Release failed: ${rel.code} ${rel.message}`);
    say(`Released ${targetId} at ${fmt(rel.data.position)}.`);

    // -------------------------------------------------------------- 5. RETREAT
    verticalTo([releaseTcp[0], releaseTcp[1], releaseTcp[2] + CFG.retreatHeight], graspYaw, CFG.transitSpeed, 'Retreat');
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
