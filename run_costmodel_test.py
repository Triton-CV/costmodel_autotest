import os
import time
import shutil
import argparse
import subprocess

from pathlib import Path

from datetime import datetime

from autotest.table_merger import merge_csv_for_modes, merge_perf_tables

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

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    env["TEST_TIMESTAMP"] = timestamp

    return env

def handle_args():
    parser = argparse.ArgumentParser()
    
    parser.add_argument(
        "--pipeline",
        nargs="+",
        choices=["collect_seeds", "baseline", "with_seeds", "analysis"],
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

def analyze():
    logs_folder = WORKSPACE / "logs"
    latest_log_folder = max(
        (p for p in logs_folder.iterdir() if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
        default=None
    )

    if not latest_log_folder.is_dir():
        print("[ERROR] Log dir '{latest_log_folder}' does not exist")
        return

    merge_csv_for_modes(latest_log_folder, latest_log_folder)

    merge_perf_tables(
        latest_log_folder / "baseline.csv", "baseline",
        latest_log_folder / "with_seeds.csv", "with_seeds", 
        WORKSPACE / "result_perf.csv" 
    )

if __name__ == '__main__':
    args = handle_args()
    pipeline = args.pipeline
    # clean_workspace()
    
    env = setup_environment()
    for mode in pipeline:
        if mode == "analysis":
            analyze()
        else:
            for testcase in get_testcases():
                testcase_path = WORKSPACE / testcase
                
                print(f'[INFO] Testcase "{testcase} started with "{mode}" mode')
                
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
                    f'[INFO] Testcase "{testcase}" finished with "{mode}" mode '
                    f'in {hours:02d}:{minutes:02d}:{seconds:02d}'
                )