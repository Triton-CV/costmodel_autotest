import os
import sys
import time
import shutil
import argparse
import subprocess

from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent
TESTCASES_FILE = WORKSPACE / "testcases.txt"

def get_testcases():
    return [
        Path(line.strip())
        for line in TESTCASES_FILE.read_text().splitlines()
        if line.strip()
    ]

def setup_environment():
    env = os.environ.copy()
    env["WORKSPACE"] = str(WORKSPACE)

    pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        str(WORKSPACE)
        if not pythonpath
        else f"{WORKSPACE}{os.pathsep}{pythonpath}"
    )

    return env

def handle_args():
    parser = argparse.ArgumentParser()
    
    parser.add_argument(
        "--mode",
        choices=["collect_seeds", "baseline", "with_seeds", "analysis", "all", "all_with_collected_seeds"],
        required=True
    )
    parser.add_argument(
        "--download_repo",
        type=lambda x: x.lower() == "true",
        default=True,
    )
    
    return parser.parse_args()

def clean_workspace():
    shutil.rmtree(WORKSPACE / "logs", ignore_errors=True)

    for testcase in get_testcases():
        testcase_dir = WORKSPACE / testcase
        shutil.rmtree(
            testcase_dir.parent / "mojo_opset" / "npu_profiling",
            ignore_errors=True,
        )
        shutil.rmtree(testcase_dir.parent / "seeds", ignore_errors=True)

if __name__ == '__main__':
    args = handle_args()
    
    if args.mode == "all":
        modes = ["collect_seeds", "baseline", "with_seeds", "analysis"]
    elif args.mode == "all_with_collected_seeds":
        modes = ["baseline", "with_seeds", "analysis"]
    else:
        modes = [args.mode]
    
    if args.mode == "all":
        clean_workspace()
    
    env = setup_environment()
    for mode in modes:
        for testcase in get_testcases():
            testcase_path = WORKSPACE / testcase
            
            print(f'[COSTMODEL_TEST] Started "{mode}" stage for testcase "{testcase}"')
            
            start_time = time.perf_counter()
            subprocess.run(
                ["python", testcase_path, 
                "--mode", mode,
                "--download_repo", str(args.download_repo).lower(),
                ],
                env=env,
                check=True
            )
            
            elapsed_time = time.perf_counter() - start_time
            hours, remainder = divmod(int(elapsed_time), 3600)
            minutes, seconds = divmod(remainder, 60)

            print(
                f'[COSTMODEL_TEST] Finished "{mode}" stage for testcase "{testcase}" '
                f'in {hours:02d}:{minutes:02d}:{seconds:02d}'
            )