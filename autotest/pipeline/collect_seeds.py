import os
import shutil

import autotest.pipeline.utils.collect_cv_seeds as collect_cv_seeds 

from pathlib import Path

def collect_seeds(testcases, pipeline):
    # pipeline.runner.reset_seeds_dir()
    pipeline.runner.make_seeds_dir()
    for testcase in testcases:
        env = create_seed_collection_env(pipeline)        
        pipeline.cache_dir.mkdir(parents=True, exist_ok=True)

        if pipeline.run_test(testcase, env):
        
            print_seeds(testcase, pipeline)
            export_seeds(testcase, pipeline)
        
        shutil.rmtree(pipeline.cache_dir, ignore_errors=True)

def export_seeds(testcase, pipeline):
    seed_table_file = pipeline.runner.seed_table_dir / f"{str(testcase)}_seeds.jsonl"
    
    if seed_table_file.exists():
        print(f"[WARNING] seed_table_file '{seed_table_file}' will be rewritten")
        
    pipeline.runner.run_callable(
        func=collect_cv_seeds.main,
        args=[
            "--cache", str(pipeline.cache_dir),
            "--format", "jsonl",
            "--out", str(seed_table_file),
        ],
        log_name="run"
    )

def print_seeds(testcase, pipeline):
    pipeline.runner.run_callable(
        func=print,
        args=f'\n===== Seed table for test_name: {testcase.script_name}__{testcase.name} =====',
        log_name="run"
    )

    pipeline.runner.run_callable(
        func=collect_cv_seeds.main,
        args=["--cache", str(pipeline.cache_dir)],
        log_name="run"
    )
                
def create_seed_collection_env(pipeline):
    env = os.environ.copy()
    
    env.setdefault("TRITON_ASCEND_CV_VARIANT_THREADS", "64")
    env.setdefault("TRITON_ALWAYS_COMPILE","1")
    env.setdefault("TRITON_ASCEND_CV_VARIANTS", "100")

    env.setdefault("TRITON_ASCEND_CV_COST_ARG_BINDINGS", "pid_x=0")
    env.setdefault("TRITON_CACHE_DIR", str(pipeline.cache_dir))

    if not env.get("TRITON_ASCEND_CV_COST_HARDWARE_CONFIG"):
        print("[WARNING] 'TRITON_ASCEND_CV_COST_HARDWARE_CONFIG' is not set")
    
    return env