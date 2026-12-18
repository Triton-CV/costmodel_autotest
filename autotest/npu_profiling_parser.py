from pathlib import Path
import pandas as pd

from autotest.table_merger import parse_kernel_status_seed

def find_perf_files(source_dir, perf_filename="kernel_details.csv"):
    if not source_dir.is_dir():
        return None
    
    mojo_packed_dir = source_dir / "mojo_packed"

    search_dir = (
        mojo_packed_dir
        if mojo_packed_dir.is_dir()
        else source_dir
    )

    return sorted(search_dir.rglob(perf_filename))

def parse_table(table_file, npu_profiling_sub_dir, kernel_names=None):
    df = pd.read_csv(table_file)

    keep_rows = ~df["Name"].str.contains("aclnn", na=False)
    if kernel_names is not None:
        keep_rows &= df["Name"].isin(kernel_names)

    result = df.loc[
        keep_rows,
        ["Name", "Input Shapes", "Input Data Types", "Duration(us)"],
    ]

    result = (
        result
        .groupby(
            ["Name", "Input Shapes", "Input Data Types"],
            as_index=False,
        )["Duration(us)"]
        .mean()
    )

    result.insert(0, "NPU profiling subdir", npu_profiling_sub_dir)

    return result

def parse_hw_950_perf(npu_profiling_dir, kernel_names, output_dir, test_script, test_name, output_filename="perf", seed_file=None):
    perf_tables = []
    for test_dir in npu_profiling_dir.iterdir():
        perf_files = find_perf_files(test_dir)

        if not perf_files:
            print(f'        [WARNING] No perf_files in "{test_dir}"')
            continue

        npu_profiling_sub_dir = test_dir.name
        
        for perf_file in perf_files:
            perf_table = parse_table(
                perf_file,
                npu_profiling_sub_dir,
                kernel_names,
            )

            perf_tables.append(perf_table)  
        
    if not perf_tables:
        print('     [ERROR] No perf tables found')
        return
    
    result = pd.concat(perf_tables, ignore_index=True)
    
    if seed_file is not None:
        seed_table = parse_kernel_status_seed(seed_file)

        result = result.merge(
            seed_table,
            on="Name",
            how="left",
        )
        
    result.insert(0, "Test Script", test_script)
    result.insert(1, "Test Name", test_name)        
        
    output_file = output_dir / f'{output_filename}.csv'
    
    result.to_csv(output_file, index=False)
    
    return output_file

import json
from pathlib import Path
import pandas as pd
from statistics import median

def parse_perf_json(
    json_file,
    kernel_names,
    output_dir,
    test_script,
    test_name,
    output_filename="perf",
    seed_file=None
):
    with open(json_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    rows = []

    for case in data["cases"]:
        case_id = case["id"]
        parameters = case.get("parameters", {})
        metrics = case.get("metrics", {})

        test_script, test_name = case_id.split("::", 1)

        profiler_span = metrics.get("profiler_span_us", {})
        e2e = metrics.get("e2e_us", {})

        # Group kernel durations by name for each sample
        kernel_samples = {}

        for sample in profiler_span.get("kernels", []):
            sample_durations = {}

            for kernel in sample:
                name = kernel["name"]

                if "aclnn" in name:
                    continue

                if kernel_names is not None and name not in kernel_names:
                    continue

                sample_durations[name] = (
                    sample_durations.get(name, 0)
                    + kernel["duration_us"]
                )

            for name, duration in sample_durations.items():
                kernel_samples.setdefault(name, []).append(duration)

        for name, durations in kernel_samples.items():
            rows.append({
                "Test Script": Path(test_script).name,
                "Test Name": test_name,
                "NPU profiling subdir": "Default",
                "Name": name,
                "Input Shapes": json.dumps(
                    parameters.get("data_lens", []),
                    separators=(",", ":"),
                ),
                "Input Data Types": parameters.get("dtype"),
                "Duration(us)": median(durations)
            })

    if not rows:
        print("[ERROR] No kernel results found")
        return

    result = pd.DataFrame(rows)

    if seed_file is not None:
        seed_table = parse_kernel_status_seed(seed_file)

        result = result.merge(
            seed_table,
            on="Name",
            how="left",
        )

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        output_file = output_dir / f"{output_filename}.csv"
        result.to_csv(output_file, index=False)

        return output_file

    return result