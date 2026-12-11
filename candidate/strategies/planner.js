/**
 * Generic collision-free path planner for ATLAS-6R (no scenario-specific code).
 *
 * Idea:
 *   1. Try the direct joint-space move. If the swept check is clear, done.
 *   2. Otherwise search a lazy 3D lattice of top-down TCP waypoints laid out in polar
 *      coordinates around the robot base (radius x angle x height). A node's IK and
 *      every edge's swept collision check are computed only when A* actually needs them.
 *      From every expanded node we also try a direct hop to the goal, so the search
 *      finishes as soon as any clear "line of sight" to the goal appears.
 *   3. Shortcut the result: greedily skip intermediate waypoints whenever the swept
 *      segment between two farther waypoints is still clear (fewer moves, shorter time).
 *
 * Everything is checked with tools.checkCollision, which uses the same swept model
 * (arm links + gripper + carried box) that moveJoints enforces, so a planned path
 * executed with moveJoints cannot collide. Deterministic: no randomness, fixed order.
 */

import { jointTime, ikTopDown, segmentFree, poseFree } from './motion.js';

// Edge cost: true move duration if the caller supplies a duration model, else a velocity-only estimate.
const defaultCost = (a, b) => jointTime(a, b) + MOVE_OVERHEAD;

const DEFAULT_LATTICE = {
  radii: [0.2, 0.28, 0.36, 0.44, 0.52, 0.6, 0.68, 0.76],
  angleStepDeg: 15,
  heights: [0.14, 0.22, 0.3, 0.4, 0.5, 0.6, 0.7, 0.82, 0.95],
};

const MOVE_OVERHEAD = 0.15;
const CONNECT_RADIUS = 0.22; // m: start connects only to lattice nodes this close (short sweeps)
const GOAL_CONNECT_RADIUS = 0.55; // m: goal hops are tried only from nodes this close (long sweeps are the expensive checks)

class MinHeap {
  constructor() { this.items = []; }
  get size() { return this.items.length; }
  push(item) {
    const a = this.items;
    a.push(item);
    let i = a.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (a[p].f < a[i].f || (a[p].f === a[i].f && a[p].seq <= a[i].seq)) break;
      [a[p], a[i]] = [a[i], a[p]];
      i = p;
    }
  }
  pop() {
    const a = this.items;
    const top = a[0];
    const last = a.pop();
    if (a.length > 0) {
      a[0] = last;
      let i = 0;
      for (;;) {
        const l = 2 * i + 1;
        const r = l + 1;
        let m = i;
        const less = (x, y) => a[x].f < a[y].f || (a[x].f === a[y].f && a[x].seq < a[y].seq);
        if (l < a.length && less(l, m)) m = l;
        if (r < a.length && less(r, m)) m = r;
        if (m === i) break;
        [a[m], a[i]] = [a[i], a[m]];
        i = m;
      }
    }
    return top;
  }
}

/**
 * Plan a list of joint waypoints from startQ to goalQ (goalQ is included as the last element).
 * @returns {{ ok: boolean, path: number[][], stats: object, message?: string }}
 */
export function planJointPath(tools, startQ, goalQ, yaw, options = {}) {
  const margins = options.margins || [0.015, 0.008, 0.0];
  for (const margin of margins) {
    const res = planWithMargin(tools, startQ, goalQ, yaw, margin, options);
    if (res.ok) return res;
  }
  return { ok: false, path: [], stats: {}, message: 'No collision-free path found at any safety margin.' };
}

function planWithMargin(tools, startQ, goalQ, yaw, margin, options) {
  const stats = { margin, expanded: 0, collisionChecks: 0, ikCalls: 0 };
  const free = (a, b) => {
    stats.collisionChecks++;
    return segmentFree(tools, a, b, margin);
  };

  // 0. If the start or goal pose itself sits inside this margin, no path can satisfy it: skip the search.
  if (margin > 0 && (!poseFree(tools, startQ, margin) || !poseFree(tools, goalQ, margin))) {
    return { ok: false, path: [], stats, message: `Start/goal pose closer than ${margin} m to an obstacle.` };
  }

  // 1. Direct move.
  if (free(startQ, goalQ)) {
    return { ok: true, path: [goalQ], stats: { ...stats, method: 'direct' } };
  }

  // 2. Lazy lattice A*.
  const lat = { ...DEFAULT_LATTICE, ...(options.lattice || {}) };
  const nA = Math.round(360 / lat.angleStepDeg);
  const nodeCache = new Map(); // key -> { q } | null (invalid)

  const ws = options.workspace;
  const nodeJoints = (ir, ia, iz) => {
    const key = `${ir},${ia},${iz}`;
    if (nodeCache.has(key)) return nodeCache.get(key);
    const r = lat.radii[ir];
    const th = (ia * lat.angleStepDeg * Math.PI) / 180;
    const p = [r * Math.cos(th), r * Math.sin(th), lat.heights[iz]];
    let node = null;
    const inside = !ws || (p[0] > ws.xMin + 0.05 && p[0] < ws.xMax - 0.05 && p[1] > ws.yMin + 0.05 && p[1] < ws.yMax - 0.05);
    if (inside) {
      // Seed IK with the start posture rotated to this base angle -> keeps a consistent arm branch.
      const dth = wrapPi(th - startQ[0]);
      const seed = [startQ[0] + dth, startQ[1], startQ[2], startQ[3], startQ[4], startQ[5] + dth];
      stats.ikCalls++;
      // Plain seeded IK (consistent arm branch). No static check here: the lazy swept edge check
      // into this node covers its endpoint, so blocked nodes are rejected only if A* ever reaches them.
      const q = ikTopDown(tools, p, yaw, seed);
      if (q) node = { q, p };
    }
    nodeCache.set(key, node);
    return node;
  };

  // Cartesian distance from a lattice index to a point.
  const nodePos = ([ir, ia, iz], pt) => {
    const th = (ia * lat.angleStepDeg * Math.PI) / 180;
    const r = lat.radii[ir];
    return Math.hypot(r * Math.cos(th) - pt[0], r * Math.sin(th) - pt[1], lat.heights[iz] - pt[2]);
  };

  const neighbours = (ir, ia, iz) => {
    const out = [];
    for (let dr = -1; dr <= 1; dr++) {
      for (let da = -1; da <= 1; da++) {
        for (let dz = -1; dz <= 1; dz++) {
          if (!dr && !da && !dz) continue;
          const r = ir + dr;
          const z = iz + dz;
          if (r < 0 || r >= lat.radii.length || z < 0 || z >= lat.heights.length) continue;
          out.push([r, (ia + da + nA) % nA, z]);
        }
      }
    }
    return out;
  };

  // Entry nodes: lattice nodes close (in joint time) to the start configuration.
  const entry = [];
  for (let ir = 0; ir < lat.radii.length; ir++) {
    for (let ia = 0; ia < nA; ia++) {
      for (let iz = 0; iz < lat.heights.length; iz++) {
        const r = lat.radii[ir];
        const th = (ia * lat.angleStepDeg * Math.PI) / 180;
        // Cheap Cartesian pre-filter before any IK.
        const sp = options.startTcp;
        if (sp && nodePos([ir, ia, iz], sp) > CONNECT_RADIUS) continue;
        entry.push([ir, ia, iz]);
      }
    }
  }

  const goalTcp = options.goalTcp || null;

  const open = new MinHeap();
  const best = new Map(); // key -> g
  const parent = new Map(); // key -> parent key
  const qOf = new Map([['start', startQ]]);
  let seq = 0;
  const cost = options.cost || defaultCost;
  // Heuristic: one straight move to the goal (admissible). heuristicWeight > 1 = weighted A*:
  // far fewer expansions, path cost at most `weight` x optimal (shortcutting then recovers most of it).
  const w = options.heuristicWeight || 1;
  const h = (q) => w * (cost(q, goalQ) - (options.cost ? 0 : MOVE_OVERHEAD));

  // Lazy A*: edges are queued with their estimated cost and swept-checked only when popped.
  // Most queued edges are never popped, so most collision checks are never paid for.
  for (const [ir, ia, iz] of entry) {
    const node = nodeJoints(ir, ia, iz);
    if (!node) continue;
    const key = `${ir},${ia},${iz}`;
    const g = cost(startQ, node.q);
    if (g < (best.get(key) ?? Infinity)) {
      best.set(key, g);
      open.push({ key, idx: [ir, ia, iz], q: node.q, parentKey: 'start', parentQ: startQ, g, f: g + h(node.q), seq: seq++ });
    }
  }

  const maxExpansions = options.maxExpansions || 1500;
  let goalParent = null;
  const closed = new Set();
  while (open.size > 0 && stats.expanded < maxExpansions) {
    const cur = open.pop();
    if (closed.has(cur.key)) continue;
    if (!free(cur.parentQ, cur.q)) continue; // deferred edge check; another parent may still reach this node
    closed.add(cur.key);
    parent.set(cur.key, cur.parentKey);
    qOf.set(cur.key, cur.q);
    stats.expanded++;

    if (cur.key === 'goal') {
      goalParent = cur.parentKey;
      break;
    }

    // Goal connection: only from lattice nodes near the goal (bounded sweep length), queued lazily
    // like any other edge. Longer hops are recovered afterwards by shortcutting.
    if (!goalTcp || nodePos(cur.idx, goalTcp) <= (options.goalConnectRadius ?? GOAL_CONNECT_RADIUS)) {
      const g = cur.g + cost(cur.q, goalQ);
      open.push({ key: 'goal', idx: null, q: goalQ, parentKey: cur.key, parentQ: cur.q, g, f: g, seq: seq++ });
    }

    for (const idx of neighbours(...cur.idx)) {
      const key = idx.join(',');
      if (closed.has(key)) continue;
      const node = nodeJoints(...idx);
      if (!node) continue;
      const g = cur.g + cost(cur.q, node.q);
      if (g >= (best.get(key) ?? Infinity)) continue;
      best.set(key, g);
      open.push({ key, idx, q: node.q, parentKey: cur.key, parentQ: cur.q, g, f: g + h(node.q), seq: seq++ });
    }
  }

  if (!goalParent) {
    return { ok: false, path: [], stats, message: `Lattice search exhausted (margin ${margin}).` };
  }

  // Rebuild path start -> ... -> goal.
  const raw = [goalQ];
  let k = goalParent;
  while (k !== 'start') {
    raw.unshift(qOf.get(k));
    k = parent.get(k);
  }
  raw.unshift(startQ);

  const path = shortcut(raw, free);
  return { ok: true, path: path.slice(1), stats: { ...stats, method: 'lattice-astar', rawWaypoints: raw.length - 1 } };
}

/** Greedy shortcutting: from each waypoint jump to the farthest waypoint still reachable in a clear sweep. */
function shortcut(path, free) {
  const out = [path[0]];
  let i = 0;
  while (i < path.length - 1) {
    let j = path.length - 1;
    while (j > i + 1 && !free(path[i], path[j])) j--;
    out.push(path[j]);
    i = j;
  }
  return out;
}

function wrapPi(a) {
  return Math.atan2(Math.sin(a), Math.cos(a));
}
