import re
import json
import pandas as pd

from pathlib import Path

KEY_COLUMNS = [
    "Test Script",
    "Test Name",
    "NPU profiling subdir",
    "Name",
    "Input Shapes",
    "Input Data Types",
]

def normalize_subdir(subdir):
    return re.sub(r"_\d{14}$", "", str(subdir))

def copy_csv_from_folder_to_result_csv(folder_path, output_path):
    folder = Path(folder_path)
    output = Path(output_path)

    csv_files = sorted(folder.glob("*.csv"))

    with output.open("w", encoding="utf-8") as outfile:
        for i, csv_file in enumerate(csv_files):
            with csv_file.open("r", encoding="utf-8") as infile:
                lines = infile.readlines()

                if i == 0:
                    outfile.writelines(lines)
                else:
                    outfile.writelines(lines[1:])

def append_result_table(source_file: Path, destination_file: Path):
    source_data = pd.read_csv(source_file)

    source_data.to_csv(
        destination_file,
        mode="a",
        header=not destination_file.exists(),
        index=False
    )

def parse_kernel_status_seed(jsonl_file):
    rows = []

    if not jsonl_file.is_file():
        raise FileNotFoundError(f"Seed table file not found: {jsonl_file}")

    with open(jsonl_file, "r") as f:
        for line in f:
            data = json.loads(line)
            rows.append({
                "Name": data["kernel_name"],
                "costmodel_status": data["status"],
                "seed": data["seed"],
            })

    df = pd.DataFrame(rows)

    if df.empty:
        return df

    result = (
        df.groupby("Name", as_index=False)
        .agg({
            "costmodel_status": lambda x: ", ".join(
                map(str, x.unique())
            ),
            "seed": lambda x: ", ".join(
                map(str, x.unique())
            ),
        })
    )

    return result

def merge_csv_for_modes(folder_path, output_folder):
    folder = Path(folder_path)
    output = Path(output_folder)
    output.mkdir(parents=True, exist_ok=True)

    for filename in ("baseline.csv", "with_seeds.csv"):
        csv_files = sorted(folder.rglob(filename))
        output_path = output / filename

        if not csv_files:
            continue

        with output_path.open("w", encoding="utf-8") as outfile:
            for i, csv_file in enumerate(csv_files):
                with csv_file.open("r", encoding="utf-8") as infile:
                    lines = infile.readlines()

                    if i == 0:
                        outfile.writelines(lines)
                    else:
                        outfile.writelines(lines[1:])

        # print(f"Merged {len(csv_files)} files into {output_path}")


def recursively_merge_csv_by_name(folder_path, output_folder, filename):
    folder = Path(folder_path)
    output = Path(output_folder)
    output.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(folder.rglob(filename))
    output_path = output / filename

    if not csv_files:
        print(f"[ERROR] Can not parse '{filename}' in '{folder_path}'")
        return

    with output_path.open("w", encoding="utf-8") as outfile:
        for i, csv_file in enumerate(csv_files):
            with csv_file.open("r", encoding="utf-8") as infile:
                lines = infile.readlines()

                if i == 0:
                    outfile.writelines(lines)
                else:
                    outfile.writelines(lines[1:])

def merge_perf_tables(
    table1_file,
    table1_tag,
    table2_file,
    table2_tag,
    output_file,
):
    df1 = pd.read_csv(table1_file)
    df2 = pd.read_csv(table2_file)

    # Normalize NPU profiling subdir timestamps
    df1["NPU profiling subdir"] = (
        df1["NPU profiling subdir"].apply(normalize_subdir)
    )
    df2["NPU profiling subdir"] = (
        df2["NPU profiling subdir"].apply(normalize_subdir)
    )

    # Проверяем, что ключи уникальны в каждой таблице.
    if df1.duplicated(KEY_COLUMNS).any():
        raise RuntimeError("Duplicate keys found in first performance table")

    if df2.duplicated(KEY_COLUMNS).any():
        raise RuntimeError("Duplicate keys found in second performance table")

    df1 = df1.rename(
        columns={"Duration(us)": f"{table1_tag}(us)"}
    )
    df2 = df2.rename(
        columns={"Duration(us)": f"{table2_tag}(us)"}
    )

    merged = df1.merge(
        df2,
        on=KEY_COLUMNS,
        how="outer",
        indicator=True,
    )

    missing_in_second = merged[merged["_merge"] == "left_only"]
    missing_in_first = merged[merged["_merge"] == "right_only"]

    for _, row in missing_in_second.iterrows():
        print(
            f"[WARNING] Key missing in second table: "
            f"{row[KEY_COLUMNS].to_dict()}"
        )

    for _, row in missing_in_first.iterrows():
        print(
            f"[WARNING] Key missing in first table: "
            f"{row[KEY_COLUMNS].to_dict()}"
        )

    merged = merged.drop(columns="_merge")

    baseline_col = f"{table1_tag}(us)"
    new_col = f"{table2_tag}(us)"

    merged["Diff(%)"] = (
        (merged[new_col] - merged[baseline_col])
        / merged[baseline_col]
        * 100
    ).round(3)

    cols = list(merged.columns)
    cols.insert(-2, cols.pop(cols.index("Diff(%)")))

    merged = merged[cols]

    merged.to_csv(output_file, index=False)