import os
import argparse

from pathlib import Path

from autotest.runner import TestRunner
from autotest.pipeline import TestPipeline

from autotest.npu_profiling_parser import parse_hw_950_perf

from autotest.misc import parse_testcases

CUR_TEST_DIR = Path(__file__).resolve().parent
TESTCASES_FILE = CUR_TEST_DIR / "testcases.txt"

MOJO_OPSET_WORKSPACE_DIR = CUR_TEST_DIR / "mojo_opset_test"
NPU_PROFILING_DIR = MOJO_OPSET_WORKSPACE_DIR / "npu_profiling"

def handle_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["collect_seeds", "baseline", "with_seeds", "analysis"],
        required=True
    )
    parser.add_argument(
        "--download_repo",
        type=lambda x: x.lower() == "true",
        default=True,
    )
    
    return parser.parse_args()

def create_pipeline(mode):
    result_parser=None
    if mode != "analysis":
        result_parser = lambda perf_dir, test_script, test_name, perf_name, seed_file=None: parse_hw_950_perf(
            NPU_PROFILING_DIR,
            None,
            perf_dir,
            test_script,
            test_name,
            perf_name,
            seed_file=seed_file
        )
    
    runner = TestRunner(
        workspace=Path(os.environ["WORKSPACE"]),
        test_dir=CUR_TEST_DIR,
        run_mode=mode,
        log_name="mojo_opset",
        npu_profiling_dir=NPU_PROFILING_DIR
    )        
    
    pipeline = TestPipeline(
        runner=runner,
        cwd=MOJO_OPSET_WORKSPACE_DIR,
        result_parser=result_parser
    )
    
    return runner, pipeline
    
if __name__ == '__main__':
    args = handle_args()  
    
    testcases = parse_testcases(TESTCASES_FILE, CUR_TEST_DIR)
    
    runner, pipeline = create_pipeline(args.mode)
    
    if args.mode == "analysis":
        pipeline.analyze()
    else:
        # TRITON_BENCH_METHOD='npu' 
        # TRITON_CACHE_DIR=$(pwd)/cache/${line} 
        # ASCEND_RT_VISIBLE_DEVICES=$npu_id MOJO_Backend=ttx pytest -sv  --reruns 1 --reruns-delay 60        
        
        env = os.environ.copy()
        env.setdefault("TRITON_BENCH_METHOD", "npu")
        env.setdefault("MOJO_Backend", "ttx")

        print(f'[COSTMODEL_TEST] run setup_hw_950_perf.sh')
        runner.run(
            command=[
                "bash", CUR_TEST_DIR / "utils" / "setup_mojo_opset_950perf.sh", 
                str(args.download_repo).lower()
            ],
            log_name="run",
            cwd=CUR_TEST_DIR,
            env=env
        )

        print(f'[COSTMODEL_TEST] run pipepine')
        pipeline.run(args.mode, testcases)