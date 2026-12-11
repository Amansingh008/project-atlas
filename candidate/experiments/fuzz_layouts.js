/**
 * Randomised robustness test (Node-only, not used by the controller).
 * Run: node candidate/experiments/fuzz_layouts.js
 * Shifts stations (+/-6 cm), obstacles (+/-4 cm) and module yaw (+/-90 deg) across the 4 public
 * obstacle scenarios with a fixed-seed LCG, runs the controller on each and reports pass rate + collisions.
 */
import fs from 'node:fs';
import { SimulationEngine } from '../../packages/simulation-engine/index.js';
import { createRobotTools } from '../../packages/robot-tools/index.js';
import { runMission } from '../controller/missionController.js';
console.log = () => {};
const P = (f) => JSON.parse(fs.readFileSync(new URL('../../scenarios/public/'+f, import.meta.url)));
const bases = ['obstacle_barrier.json','obstacle_pillar_shifted.json','obstacle_inner_block.json','soak_test_fault.json'].map(P);
let s = 12345; const rnd = () => (s = (s * 1103515245 + 12345) % 2147483648) / 2147483648;
let pass=0, total=0, coll=0; const fails=[];
for (let i=0;i<60;i++){
  const sc = structuredClone(bases[i%4]);
  const dxs=(rnd()-0.5)*0.12, dys=(rnd()-0.5)*0.12, dxd=(rnd()-0.5)*0.12, dyd=(rnd()-0.5)*0.12;
  sc.platforms[0].position[0]+=dxs; sc.platforms[0].position[1]+=dys; sc.objects[0].position[0]+=dxs; sc.objects[0].position[1]+=dys;
  sc.objects[0].yaw = (rnd()-0.5)*Math.PI;
  sc.platforms[1].position[0]+=dxd; sc.platforms[1].position[1]+=dyd; sc.destination.position[0]+=dxd; sc.destination.position[1]+=dyd;
  for (const o of sc.obstacles){ o.position[0]+=(rnd()-0.5)*0.08; o.position[1]+=(rnd()-0.5)*0.08; }
  const t = createRobotTools(new SimulationEngine(sc,{seed:Math.floor(rnd()*1000)}));
  const r = await runMission(t,{});
  total++; if (r.success) pass++; else fails.push([i, sc.id, r.log.slice(-2)]);
  coll += t.getMissionStatus().data.metrics.collisionCount;
}
process.stdout.write(`fuzz: ${pass}/${total} passed, total collisions=${coll}\n`); for(const f of fails) process.stdout.write(JSON.stringify(f)+'\n');
