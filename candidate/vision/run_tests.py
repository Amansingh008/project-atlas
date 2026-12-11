"""Run everything: geometry unit tests, synthetic end-to-end, real-photo stress test, FPS benchmark.

    python run_tests.py
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
if not os.path.exists(os.path.join(HERE, "samples", "synthetic_red_box.mp4")):
    subprocess.run([sys.executable, os.path.join(HERE, "tests", "synthetic.py")], check=True)

steps = [
    ("Mask geometry unit tests", ["tests/test_geometry.py"]),
    ("End-to-end synthetic (LOST -> REACQUIRING -> TRACKING)", ["tests/test_end_to_end.py"]),
    ("Real-photo stress test (occluder, distractor, hallucination check)", ["tests/test_real_video.py"]),
    ("Sustained FPS benchmark", ["tests/benchmark_fps.py", "--video", "samples/astronaut_pan.mp4",
                                 "--prompt", "the orange spacesuit"]),
]
failed = []
for name, cmd in steps:
    print(f"\n=== {name} ===", flush=True)
    if cmd[0] == "tests/benchmark_fps.py" and not os.path.exists(os.path.join(HERE, "samples", "astronaut_pan.mp4")):
        cmd = cmd[:1]
    r = subprocess.run([sys.executable, *cmd], cwd=HERE)
    if r.returncode != 0:
        failed.append(name)
print("\n" + ("ALL PASSED" if not failed else f"FAILED: {failed}"))
sys.exit(1 if failed else 0)
