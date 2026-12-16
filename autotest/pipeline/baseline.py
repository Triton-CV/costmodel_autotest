import os

from autotest.table_merger import copy_csv_from_folder_to_result_csv

def create_baseline_env():
    env = os.environ.copy()

    env.pop("TRITON_ASCEND_CV_VARIANTS", None)        
    env.pop("TRITON_ASCEND_CV_VARIANT_THREADS", None)
    env.pop("TRITON_ASCEND_CV_COST_ARG_BINDINGS", None)
    env.pop("TRITON_ASCEND_CV_COST_HARDWARE_CONFIG", None)

    return env

def baseline(testcases, pipeline):
    # result_table_file = pipeline.runner.baseline_perf_dir / "baseline_perf.csv"
    result_table_file = pipeline.runner.perf_dir / "baseline.csv"

    env = create_baseline_env()
    for testcase in testcases:
        if pipeline.run_test(testcase, env):
            test_result_file = pipeline.result_parser(
                pipeline.runner.log_dir, 
                testcase.script_name, 
                testcase.name, 
                str(testcase)
            )
            
            # append_result_table(
            #     source_file=test_result_file,
            #     destination_file=result_table_file
            # )
                                
        pipeline.runner.remove_npu_profiling_dir()

    copy_csv_from_folder_to_result_csv(pipeline.runner.log_dir, result_table_file)