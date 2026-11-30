import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path


RL4BG_URL = "https://github.com/MLD3/RL4BG.git"
RL4BG_COMMIT = "c9e2189d44566d195bacb2e2d3b6d3a9aed1faed"


def setup_rl4bg(target_dir: Path) -> None:
    """Download and prepare the RL4BG simulator."""

    target_dir = target_dir.resolve()
    destination = target_dir / "bgp"

    if destination.exists():
        raise FileExistsError(
            f"BGP already exists at {destination}. "
            "Existing installation will not be overwritten."
        )

    with tempfile.TemporaryDirectory(
        ignore_cleanup_errors=True
    ) as temp_dir:
        repo_dir = Path(temp_dir) / "RL4BG"
        print("Cloning RL4BG...")

        subprocess.run(
            ["git", "clone", RL4BG_URL, str(repo_dir)],
            check=True,
        )

        subprocess.run(
            ["git", "checkout", "--detach", RL4BG_COMMIT],
            cwd=repo_dir,
            check=True,
        )

        # NumPy 2.x compatibility fixes.
        files_to_patch = [
            "bgp/pid_tester.py",
            "bgp/simglucose/simulation/scenario_gen.py",
        ]

        for relative_path in files_to_patch:
            file_path = repo_dir / relative_path
            content = file_path.read_text(encoding="utf-8")
            count = content.count("np.infty")
            content = content.replace("np.infty", "np.inf")
            file_path.write_text(content, encoding="utf-8")

            print(f"Patched {relative_path}: {count} replacements")

        target_dir.mkdir(parents=True, exist_ok=True)

        shutil.copytree(
            repo_dir / "bgp",
            destination,
            ignore=shutil.ignore_patterns(
                "__pycache__", "*.pyc", "*.pyo"
            ),
        )

    print(f"RL4BG commit: {RL4BG_COMMIT}")
    print(f"BGP installed at: {destination}")
    print("Setup completed successfully.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Prepare the RL4BG glucose simulator."
    )

    parser.add_argument(
        "--target",
        type=Path,
        required=True,
        help="Directory in which to install bgp/",
    )

    args = parser.parse_args()

    setup_rl4bg(args.target)