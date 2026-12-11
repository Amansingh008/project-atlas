# Level 1 Engineering Questionnaire (~3 minutes)

Save your brief answers to `candidate/notes/level-01-answers.md` and commit them with your Level 1 code and `assessment/results.json`. Two to four sentences per question is plenty.

1. **Language & Routing Approach**: Which language did you choose, and how does your controller dynamically plan collision-free 3D paths across `baseline`, `obstacle_barrier`, `obstacle_pillar_shifted`, and `obstacle_inner_block`?
Ans: I went with JavaScript because it's the default setup and the same controller runs in both the terminal and the 3D dashboard. I didn't want separate logic for each scenario, so the controller reads the box, the destination and the obstacles from `scanEnvironment()` and hands everything to one planner. That planner first tries a direct move. If the direct move is blocked, it searches a grid of waypoints around the robot base using A*, then removes any waypoints it doesn't actually need. The barrier, the pillar and the inner rack are all handled by the same code. Usually the result is just 2–3 moves.

2. **Physical Limits & Swept Collisions**: Which simulator rule (3D coordinates, swept link/carried-box collision, IK branch selection, grasp range, or safe release height) mattered most when designing your controller?
Ans: The swept collision check mattered most to me, because it includes the box I'm carrying, not just the arm. I check each move with `checkCollision` and then execute that exact same move with `moveJoints`, so what I tested is exactly what runs. I also learned that IK can give more than one arm posture for the same point, and sometimes the default one hits something. So my controller tries every posture and picks one that's collision-free. If none works, it stops and says which link would hit what, instead of crashing into it.

3. **Fault & Uncertainty Recovery**: How did you diagnose and handle `GRIPPER_SLIP_FAULT` and bounded sensor uncertainty in `soak_test_fault`?
Ans: After closing the gripper, I never assume it worked: I always check `inspectGripper()` to confirm it's actually holding the box. If it slipped, the robot opens the gripper, moves back up, measures the box again and retries, with a limit of 3 attempts. For the sensor noise, I noticed that the position reading becomes exact once the box is held. So right after grabbing it, I measure where the box really sits inside the gripper and adjust the drop-off point by that amount. Because of this, the noisy soak test still places the box with 0.0 mm error.

4. **Custom Scenario & Verification**: What custom scenario did you add under `candidate/experiments/`, what obstacle layout could still break your solution, and name one detail you verified yourself instead of trusting an AI assistant on faith.
Ans: I added four scenarios:
- two tall pillars with a narrow gap between them
- a high wall plus a rack near the base, with noise and two slips in a row
- a drop-off station behind the robot
- one that is deliberately impossible, to check that the robot stops safely

I also wrote a small fuzz test that randomly shifts 60 layouts. 49 passed with zero collisions. When I looked at the 11 that failed, the box simply couldn't be reached without hitting something, so no planner could solve them. A very narrow gap that only fits through with zero safety margin could still trip my planner. One thing I checked myself: I ran the impossible scenario and confirmed in the logs that the robot stopped before moving and reported `collisions=0`, rather than just trusting that the abort logic worked.






