"""Run all legacy graders and fail even when a grader only prints failures."""
import os
from pathlib import Path
import re
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
failed = []
for week in range(1, 5):
    directory = root / "tests" / f"week{week}"
    paths = [str(root), str(root / "clownpiece")]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths))
    result = subprocess.run([sys.executable, "grade_all.py"], cwd=directory,
                            env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    scores = re.findall(r"(?i)score: *(\d+)/(\d+)", result.stdout)
    print(f"Week {week}", ", ".join(f"{a}/{b}" for a, b in scores), flush=True)
    if result.returncode or len(scores) != (4 if week == 3 else 1) or any(
            a != b or int(b) == 0 for a, b in scores):
        print(result.stdout)
        failed.append(week)
if failed:
    sys.exit(f"Failed graders: {failed}")
