import os

from autotest.table_merger import copy_csv_from_folder_to_result_csv

def with_seeds(testcases, pipeline):
    # result_table_file = pipeline.runner.with_seeds_perf_dir / "with_seeds_perf.csv"
    result_table_file = pipeline.runner.perf_dir / "with_seeds.csv"
            
    for testcase in testcases:
        seed_table_file = pipeline.runner.seed_table_dir / f"{str(testcase)}_seeds.jsonl"
            
        env = create_with_seeds_env(seed_table_file)
        
        if not seed_table_file.is_file():
            print(f"    [WARNING] Test '{str(testcase)}' skipped: seed table file not found in {seed_table_file}\n")
            continue

        if pipeline.run_test(testcase, env):
            test_result_file = pipeline.result_parser(
                pipeline.runner.log_dir, 
                testcase.script_name, 
                testcase.name,
                str(testcase),
                seed_file=seed_table_file
            )
            
            # append_result_table(
            #     source_file=test_result_file,
            #     destination_file=result_table_file
            # )
                        
        pipeline.runner.remove_npu_profiling_dir()

    copy_csv_from_folder_to_result_csv(pipeline.runner.log_dir, result_table_file)

def create_with_seeds_env(seed_table_file):
    env = os.environ.copy()

    env.pop("TRITON_ASCEND_CV_VARIANTS", None)        
    env.pop("TRITON_ASCEND_CV_VARIANT_THREADS", None)
    env.pop("TRITON_ASCEND_CV_COST_ARG_BINDINGS", None)
    env.pop("TRITON_ASCEND_CV_COST_HARDWARE_CONFIG", None)

    env.setdefault("TRITON_ASCEND_CV_SEED_TABLE", seed_table_file)

    return env