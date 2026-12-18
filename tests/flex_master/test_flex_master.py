import os
import argparse

from pathlib import Path

from autotest.runner import TestRunner
from autotest.npu_profiling_parser import parse_perf_json

from autotest.pipeline import *
from autotest.misc import parse_testcases

CUR_TEST_DIR = Path(__file__).resolve().parent
TESTCASES_FILE = CUR_TEST_DIR / "testcases.txt"

# Mojo infrastructure
MOJO_OPSET_WORKSPACE_DIR = CUR_TEST_DIR / "mojo_opset"

# misc
# NPU_PROFILING_DIR = MOJO_OPSET_WORKSPACE_DIR / "npu_profiling"
RESULT_JSON = MOJO_OPSET_WORKSPACE_DIR / "tests" / "performance" / "results" / "current.json"
NPU_PROFILING_DIR = None

# kernel_names = [
#     "flex_attention_kernel",
#     "flex_attention_backward_dq_kernel",
#     "flex_attention_backward_dkdv_kernel",
#     "flex_attention_backward_dkdv_kernel_tasklist"
# ]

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
        result_parser = lambda perf_dir, test_script, test_name, perf_name, seed_file=None: parse_perf_json(
            RESULT_JSON,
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
        log_name="flex_master",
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
        env = os.environ.copy()

        runner.run(
            command=[
                "bash", CUR_TEST_DIR / "setup_flex_master.sh",
                str(args.download_repo).lower(),
            ],
            log_name="run",
            cwd=CUR_TEST_DIR,
            env=env
        )

        pipeline.run(args.mode, testcases)