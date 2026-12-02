import os
import sys
import shutil
import argparse
import subprocess

from pathlib import Path

from autotest.runner import TestRunner
from autotest.npu_profiling_parser import parse_hw_950_perf

from autotest.pipeline import TestPipeline
from autotest.misc import parse_testcases

CUR_TEST_DIR = Path(__file__).resolve().parent
TESTCASES_FILE = CUR_TEST_DIR / "testcases.txt"

# Mojo infrastructure
MOJO_OPSET_WORKSPACE_DIR = CUR_TEST_DIR / "mojo_opset"
MOJO_OPSET_TEST_SCRIPT = MOJO_OPSET_WORKSPACE_DIR / "mojo_opset" / "tests" / "perf" / "test_flex_attention_mfu_ext.py"

# misc
NPU_PROFILING_DIR = MOJO_OPSET_WORKSPACE_DIR / "npu_profiling"

test_names = [
    "test_flex_attention_full_perf",
    "test_flex_attention_sparse_perf",
    "test_flex_attention_bd_concat_perf",
    "test_flex_attention_block_diag_causal_perf"
]

kernel_names = [
    "flex_attention_kernel",
    "flex_attention_backward_dq_kernel",
    "flex_attention_backward_dkdv_kernel",
    "flex_attention_backward_dkdv_kernel_tasklist"
]

def handle_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["collect_seeds", "baseline", "with_seeds", "analysis"],
        required=True
    )
    
    return parser.parse_args()

def create_pipeline(mode):
    result_parser=None
    if mode != "analysis":
        result_parser = lambda perf_dir, test_script, test_name, perf_name, seed_file=None: parse_hw_950_perf(
            NPU_PROFILING_DIR,
            kernel_names,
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
        log_name="flex_attention",
        npu_profiling_dir=NPU_PROFILING_DIR
    )        
    
    pipeline = TestPipeline(
        runner=runner,
        test_script=MOJO_OPSET_TEST_SCRIPT,
        cwd=MOJO_OPSET_WORKSPACE_DIR,
        result_parser=result_parser
    )
    
    return runner, pipeline
    
if __name__ == '__main__':
    args = handle_args()  
    
    testcases = [
        (CUR_TEST_DIR / test_file, test_name)
        for test_file, test_name in parse_testcases(TESTCASES_FILE)
    ]
    
    runner, pipeline = create_pipeline(args.mode)
    
    if args.mode == "analysis":
        pipeline.analyze(test_names)
    else:
        env = os.environ.copy()

        runner.run(
            command=["bash", CUR_TEST_DIR / "utils" / "setup_hw_950_perf.sh"],
            log_name="run",
            cwd=CUR_TEST_DIR,
            env=env
        )

        pipeline.run(args.mode, testcases)