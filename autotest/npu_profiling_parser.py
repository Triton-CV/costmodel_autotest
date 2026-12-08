from pathlib import Path
import pandas as pd

from autotest.table_merger import parse_kernel_status_seed

def find_perf_file(source_dir, perf_filename="kernel_details.csv"):
    if not source_dir.is_dir():
        return None
    
    mojo_packed_dir = source_dir / "mojo_packed"
    if mojo_packed_dir.is_dir():
        perf_files = list(mojo_packed_dir.rglob(perf_filename))
    else:
        perf_files = list(source_dir.rglob(perf_filename))
        
    if len(perf_files) > 1:
        raise RuntimeError(
            f"Expected exactly one perf file in {mojo_packed_dir}, "
            f"found {len(perf_files)}.\n"
            f"Logic for multiple perf files is not implemented."
        )
    elif len(perf_files) < 1:
        return None
        
    perf_file = perf_files[0]
    
    return perf_file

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
        perf_file = find_perf_file(test_dir)

        if perf_file is None:
            print(f'        [WARNING] No perf_file in "{test_dir}"')
            continue

        npu_profiling_sub_dir = test_dir.name
        perf_table = parse_table(perf_file, npu_profiling_sub_dir, kernel_names)
        perf_tables.append(perf_table)
        
    if not perf_tables:
        print('     [ERROR] No perf tables found')
        return
    
    result = pd.concat(perf_tables, ignore_index=True)
    
    if seed_file is not None:
        seed_table = parse_kernel_status_seed(seed_file)

        result = result.merge(
            seed_table,
            on=["Name", "hash"],
            how="left",
        )
        
    result.insert(0, "Test Script", test_script)
    result.insert(1, "Test Name", test_name)        
        
    output_file = output_dir / f'{output_filename}.csv'
    
    result.to_csv(output_file, index=False)
    
    return output_file