import os
import shutil
import autotest.utils.collect_cv_seeds as collect_cv_seeds

from pathlib import Path

from autotest.npu_profiling_parser import parse_hw_950_perf
from autotest.table_merger import merge_perf_tables, append_result_table

class TestPipeline:
    def __init__(
        self,
        runner,
        test_script,
        cwd,
        result_parser
    ):
        self.runner = runner
        self.cache_dir = self.runner.test_dir / "cache"
        self.cwd = cwd
        self.result_parser = result_parser
        
    def run(self, mode, test_names):
        handlers = {
            "collect_seeds": self.collect_seeds,
            "baseline": self.baseline,
            "with_seeds": self.with_seeds,
        }

        handlers[mode](test_names)
                
    def run_test(self, test_script, test_name, env):
        self.runner.run(
            command=["pytest", "-s", "-v", f"{test_script}::{test_name}"],
            log_name=test_name,
            env=env,
            cwd=self.cwd
        )
        
    def collect_seeds(self, testcases):
        self.runner.reset_seeds_dir()
        # self.runner.seed_table_file.unlink(missing_ok=True)
        for test_script, test_name in testcases:
            env = self._create_seed_collection_env()        
            self.cache_dir.mkdir(parents=True, exist_ok=True)

            self.run_test(test_script, test_name, env)
            
            self._print_seeds(test_script, test_name)
            self._export_seeds(test_script, test_name)
            
            shutil.rmtree(self.cache_dir, ignore_errors=True)
     
    def baseline(self, testcases):
        result_table_file = self.runner.baseline_perf_dir / "baseline_perf.csv"
        
        env = self._create_baseline_env()
        for test_script, test_name in testcases:
            self.run_test(test_script, test_name, env)
            
            output_filename = f"{test_script.name}__{test_name}"
            test_result_file = self.result_parser(
                self.runner.baseline_perf_dir, 
                test_script.name, 
                test_name, 
                output_filename, 
            )
            
            append_result_table(
                source_file=test_result_file,
                destination_file=result_table_file
            )
            
            test_result_file.unlink(missing_ok=True)
            self.runner.remove_npu_profiling_dir()            
            
    def with_seeds(self, testcases):
        result_table_file = self.runner.with_seeds_perf_dir / "with_seeds_perf.csv"
             
        for test_script, test_name in testcases:
            seed_filename=f"{test_script.name}__{test_name}"
            seed_table_file = self.runner.seed_table_dir / f"{seed_filename}_seeds.jsonl"
                
            env = self._create_with_seeds_env(seed_table_file)
            self.run_test(test_script, test_name, env)
            
            output_filename = f"{test_script.name}__{test_name}"
            test_result_file = self.result_parser(
                self.runner.with_seeds_perf_dir, 
                test_script.name, 
                test_name, 
                output_filename, 
                seed_file=seed_table_file
            )
            
            append_result_table(
                source_file=test_result_file,
                destination_file=result_table_file
            )
            
            test_result_file.unlink(missing_ok=True)
            self.runner.remove_npu_profiling_dir()
    
    def analyze(self, test_names):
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
    
    def _export_seeds(self, test_script, test_name):
        seed_filename=f"{test_script.name}__{test_name}"
        seed_table_file = self.runner.seed_table_dir / f"{seed_filename}_seeds.jsonl"
        self.runner.run_callable(
            func=collect_cv_seeds.main,
            args=[
                "--cache", str(self.cache_dir),
                "--format", "jsonl",
                "--out", str(seed_table_file),
            ],
            log_name="run"
        )
    
    def _print_seeds(self, test_script, test_name):
        self.runner.run_callable(
            func=print,
            args=f'\n===== Seed table for test_name: {test_script.name}__{test_name} =====',
            log_name="run"
        )

        self.runner.run_callable(
            func=collect_cv_seeds.main,
            args=["--cache", str(self.cache_dir)],
            log_name="run"
        )
                  
    def _create_seed_collection_env(self):
        env = os.environ.copy()
        
        env.setdefault("TRITON_ASCEND_CV_VARIANT_THREADS", "64")
        env.setdefault("TRITON_ALWAYS_COMPILE","1")
        env.setdefault("TRITON_ASCEND_CV_VARIANTS", "100")

        env.setdefault("TRITON_ASCEND_CV_COST_ARG_BINDINGS", "pid_x=0")
        env.setdefault("TRITON_CACHE_DIR", str(self.cache_dir))

        if not env.get("TRITON_ASCEND_CV_COST_HARDWARE_CONFIG"):
            print("[WARNING] 'TRITON_ASCEND_CV_COST_HARDWARE_CONFIG' is not set")
        
        return env 
    
    def _create_baseline_env(self):
        env = os.environ.copy()

        env.pop("TRITON_ASCEND_CV_VARIANTS", None)        
        env.pop("TRITON_ASCEND_CV_VARIANT_THREADS", None)
        env.pop("TRITON_ASCEND_CV_COST_ARG_BINDINGS", None)
        env.pop("TRITON_ASCEND_CV_COST_HARDWARE_CONFIG", None)

        return env 
    
    def _create_with_seeds_env(self, seed_table_file):
        env = os.environ.copy()

        env.pop("TRITON_ASCEND_CV_VARIANTS", None)        
        env.pop("TRITON_ASCEND_CV_VARIANT_THREADS", None)
        env.pop("TRITON_ASCEND_CV_COST_ARG_BINDINGS", None)
        env.pop("TRITON_ASCEND_CV_COST_HARDWARE_CONFIG", None)

        env.setdefault("TRITON_ASCEND_CV_SEED_TABLE", seed_table_file)

        return env