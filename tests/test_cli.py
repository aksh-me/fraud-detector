import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).parents[1]


def test_train_command_runs_from_repo_root_and_explains_missing_data(tmp_path):
    # The exact command the README and app tell people to run, from the repo root.
    result = subprocess.run(
        [sys.executable, "-c", f"from fraud.train import main; main(r'{tmp_path}')"],
        cwd=REPO, capture_output=True, text=True,
    )
    assert result.returncode == 1, result.stderr
    assert "fraudTrain.csv" in result.stdout
    assert "Traceback" not in result.stderr
