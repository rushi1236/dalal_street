import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS_DIR = ROOT / "tests"

result = subprocess.run([
    sys.executable, "-m", "pytest", str(TESTS_DIR),
    "-v", "--tb=short",
    f"--ignore={TESTS_DIR / 'run_all_tests.py'}"
], cwd=str(ROOT))

sys.exit(result.returncode)
