import time
import subprocess

from autotest.pipeline.collect_seeds import collect_seeds 
from autotest.pipeline.baseline import baseline
from autotest.pipeline.with_seeds import with_seeds

from autotest.npu_profiling_parser import parse_hw_950_perf
from autotest.table_merger import merge_perf_tables, append_result_table

class TestPipeline:
    def __init__(
        self,
        runner,
        cwd,
        result_parser
    ):
        self.runner = runner
        self.cache_dir = self.runner.test_dir / "cache"
        self.cwd = cwd
        self.result_parser = result_parser
        
    def run(self, mode, testcases):
        handlers = {
            "collect_seeds": collect_seeds,
            "baseline": baseline,
            "with_seeds": with_seeds,
        }

        handlers[mode](testcases, self)
                
    def run_test(self, testcase, env):
        print(f"    [INFO] Test '{testcase.name}' started")

        start_time = time.perf_counter()
        try:
            self.runner.run(
                command=["pytest", "-s", "-v", f"{testcase.script_path}::{testcase.name}"],
                log_name=testcase.name,
                env=env,
                cwd=self.cwd
            )

            elapsed_time = time.perf_counter() - start_time
            hours, remainder = divmod(int(elapsed_time), 3600)
            minutes, seconds = divmod(remainder, 60)

            print(
                f"    [INFO] Test '{testcase.name}' finished "
                f'in {hours:02d}:{minutes:02d}:{seconds:02d}\n'
            )
            return True
        except subprocess.CalledProcessError as e:
            print(f"    [ERROR] Test '{testcase.name}' failed with exit code {e.returncode}\n")
            return False
    
    def analyze(self):
        baseline_perf_file = self.runner.baseline_perf_dir / "baseline_perf.csv"
        if not baseline_perf_file.is_file():
            raise FileNotFoundError(f"Baseline perf file not found: {baseline_perf_file}")

        with_seeds_perf_file = self.runner.with_seeds_perf_dir / "with_seeds_perf.csv"                
        if not with_seeds_perf_file.is_file():
            raise FileNotFoundError(f"With seeds perf file not found: {with_seeds_perf_file}")
        
        merge_perf_tables(
            baseline_perf_file, "baseline", 
            with_seeds_perf_file, "with_seeds", 
            self.runner.analysis_results_dir / "result_perf.csv" 
        )

__all__ = ["TestPipeline"]