from pathlib import Path

from autotest.testcase import TestCase

def parse_testcases(testcases_file: Path, base_dir: Path) -> list[TestCase]:
    testcases = []

    with testcases_file.open() as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line or line.startswith("#"):
                continue

            try:
                test_script, test_name = line.split("::", maxsplit=1)
            except ValueError:
                raise ValueError(
                    f"Invalid testcase at line {line_number}: {line}"
                )

            testcases.append(
                TestCase(
                    script_path=base_dir / Path(test_script),
                    name=test_name
                )
            )

    return testcases