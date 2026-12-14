import os
import shutil
import subprocess

from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr

class TestRunner:
    def __init__(
        self,
        workspace: Path,
        test_dir: Path,
        run_mode: str,
        log_name: str,
        npu_profiling_dir: Path
    ):
        self.workspace = workspace
        self.test_dir = test_dir
        self.run_mode = run_mode
        self.npu_profiling_dir = npu_profiling_dir

        self.seed_table_dir = self.test_dir / "seeds"

        timestamp = os.environ.get("TEST_TIMESTAMP")                                
        self.log_dir = workspace / "logs" / timestamp / log_name / run_mode
        self.perf_dir = workspace / "logs" / timestamp / log_name

        self.baseline_perf_dir = workspace / "logs" / timestamp / log_name / "baseline" 
        self.with_seeds_perf_dir = workspace / "logs" / timestamp / log_name / "with_seeds"
        
        self.analysis_results_dir = workspace / "logs" / log_name / "analysis"
         
        self._prepare()
                       
    def remove_npu_profiling_dir(self):
        shutil.rmtree(self.npu_profiling_dir, ignore_errors=True)
                       
    def reset_seeds_dir(self):
        shutil.rmtree(self.seed_table_dir, ignore_errors=True)
        self.seed_table_dir.mkdir(parents=True, exist_ok=True)  
        
    def make_seeds_dir(self):
        self.seed_table_dir.mkdir(parents=True, exist_ok=True)        

    def _prepare(self):        
        shutil.rmtree(self.log_dir, ignore_errors=True)
        self.remove_npu_profiling_dir()

        self.log_dir.mkdir(parents=True, exist_ok=True)
                
    def run(self, command, log_name, cwd=None, env=None):
        log_file = self.log_dir / f"{log_name}.log"
        
        with open(log_file, "a") as log:
            subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
                cwd=cwd,
                check=True
            )  
            
    def run_callable(self, func, args, log_name):
        log_file = self.log_dir / f"{log_name}.log"

        with open(log_file, "a") as log:
            with redirect_stdout(log), redirect_stderr(log):
                func(args)