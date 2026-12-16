import os
import time
import shutil
import argparse
import subprocess

from pathlib import Path

from datetime import datetime

from autotest.table_merger import recursively_merge_csv_by_name, merge_perf_tables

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

def get_latest_log_folder():
    logs_folder = WORKSPACE / "logs"
    latest_log_folder = max(
        (p for p in logs_folder.iterdir() if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
        default=None
    ) 

    return latest_log_folder

def analyze(env):
    logs_folder = WORKSPACE / "logs"
    latest_log_folder = get_latest_log_folder()

    if not latest_log_folder.is_dir():
        print("[ERROR] Log dir '{latest_log_folder}' does not exist")
        return

    # merge_csv_for_modes(latest_log_folder, latest_log_folder)

    baseline_perf_file = WORKSPACE / "baseline.csv"
    if not baseline_perf_file.is_file():
        raise FileNotFoundError(f"Baseline perf file not found: {baseline_perf_file}")

    with_seeds_perf_file = WORKSPACE / "with_seeds.csv"                
    if not with_seeds_perf_file.is_file():
        raise FileNotFoundError(f"With seeds perf file not found: {with_seeds_perf_file}")    

    timestamp = env["TEST_TIMESTAMP"]
    result_file = WORKSPACE / f"result_perf_{timestamp}.csv"

    merge_perf_tables(
        baseline_perf_file, "baseline",
        with_seeds_perf_file, "with_seeds", 
        result_file
    )

    print(f"[INFO] 'Baseline' vs 'with seeds' analysis is written to '{result_file}'")

if __name__ == '__main__':
    args = handle_args()
    pipeline = args.pipeline
    # clean_workspace()
    
    env = setup_environment()
    for mode in pipeline:
        if mode == "analysis":
            analyze(env)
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

                latest_log_folder = get_latest_log_folder()

                if mode == "baseline":
                    recursively_merge_csv_by_name(latest_log_folder, WORKSPACE, "baseline.csv")
                elif mode == "with_seeds":
                    recursively_merge_csv_by_name(latest_log_folder, WORKSPACE, "with_seeds.csv")
                
                elapsed_time = time.perf_counter() - start_time
                hours, remainder = divmod(int(elapsed_time), 3600)
                minutes, seconds = divmod(remainder, 60)

                print(
                    f'[INFO] Testcase "{testcase}" finished with "{mode}" mode '
                    f'in {hours:02d}:{minutes:02d}:{seconds:02d}'
                )