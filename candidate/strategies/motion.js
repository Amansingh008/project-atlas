/**
 * Motion helpers shared by the planner and the mission controller.
 * Pure ES module (no Node-only imports) so it runs in the CLI and the browser dashboard.
 */

// Max joint speeds (rad/s) from docs/API_AND_ROBOT.md — used only to estimate motion time.
export const JOINT_MAX_VEL = [2.2, 2.0, 2.4, 3.2, 3.2, 4.0];

/** Estimated motion time between two joint configurations (slowest joint dominates). */
export function jointTime(a, b) {
  let t = 0;
  for (let i = 0; i < 6; i++) {
    const ti = Math.abs(a[i] - b[i]) / JOINT_MAX_VEL[i];
    if (ti > t) t = ti;
  }
  return t;
}

/** Top-down IK for a TCP position + yaw. Returns joints or null if unreachable. */
export function ikTopDown(tools, position, yaw, seedJoints) {
  const res = tools.solveIK({ position, yaw }, seedJoints ? { seedJoints } : {});
  if (!res.ok) return null;
  return res.data.joints;
}

/**
 * Collision-aware IK: among all IK branches (sorted closest to the seed), return the first
 * configuration that is collision-free. If every branch collides, return the contacts of the
 * nearest one so the caller can report *why* the pose is infeasible.
 * @returns {{ q: number[] | null, reason?: string }}
 */
export function ikFree(tools, position, yaw, seedJoints, margin = 0) {
  const res = tools.solveIK({ position, yaw }, seedJoints ? { seedJoints } : {});
  if (!res.ok) return { q: null, reason: `${res.code}: ${res.message}` };
  const sols = (res.data.allSolutions || []).map((s) => s.joints || s);
  if (sols.length === 0) sols.push(res.data.joints);
  let firstContacts = null;
  for (const q of sols) {
    const c = tools.checkCollision(q, { safetyMargin: margin });
    if (c.ok && !c.data.colliding) return { q };
    if (!firstContacts && c.ok) firstContacts = c.data.contacts;
  }
  const why = (firstContacts || []).slice(0, 2).map((c) => `${c.link} hits ${c.obstacle}`).join(', ');
  return { q: null, reason: `every IK branch collides (${why || 'unknown contact'})` };
}

/** True if the swept joint-space segment a -> b is collision-free (with an optional safety margin). */
export function segmentFree(tools, a, b, margin = 0) {
  const res = tools.checkCollision({ fromJoints: a, toJoints: b }, { safetyMargin: margin });
  return res.ok && !res.data.colliding;
}

/** True if a single configuration is collision-free. */
export function poseFree(tools, q, margin = 0) {
  const res = tools.checkCollision(q, { safetyMargin: margin });
  return res.ok && !res.data.colliding;
}

/** TCP position for a joint configuration (via forward kinematics). */
export function tcpOf(tools, q) {
  const fk = tools.computeFK(q);
  if (!fk.ok) return null;
  const tcp = fk.data.tcp;
  return tcp.position || tcp;
}

/** Wrap an angle into a symmetric range around 0 with the given period. */
export function wrapPeriod(angle, period) {
  let a = angle % period;
  if (a > period / 2) a -= period;
  if (a <= -period / 2) a += period;
  return a;
}

/**
 * Exact move-time model, built from the robot spec at runtime (getRobotSpec), mirroring the
 * simulator's synchronized trapezoidal profile: per joint, triangular if the move is short,
 * trapezoidal otherwise; slowest joint wins; plus fixed per-command overhead.
 * Used as the planner's cost so "fewer, well-shaped moves" is rewarded the way the clock does.
 */
export function makeDurationModel(spec) {
  const joints = spec.joints;
  const overhead = spec.timing.moveCommandOverhead;
  return (qA, qB, speedScale = 1.0, withOverhead = true) => {
    let t = 0;
    for (let i = 0; i < joints.length; i++) {
      const dq = Math.abs(qB[i] - qA[i]);
      if (dq < 1e-9) continue;
      const v = joints[i].maxVelocity * speedScale;
      const a = joints[i].maxAcceleration * speedScale;
      const ti = dq <= (v * v) / a ? 2 * Math.sqrt(dq / a) : dq / v + v / a;
      if (ti > t) t = ti;
    }
    return t + (withOverhead ? overhead : 0);
  };
}
