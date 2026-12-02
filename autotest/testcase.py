from dataclasses import dataclass
from pathlib import Path

@dataclass
class TestCase:
    script_path: Path
    name: str

    def __init__(self, script_path: Path, name: str):
        self.script_path = script_path
        self.script_name = script_path.name

        self.name = name

    def __str__(self) -> str:
        return f"{self.script_name}__{self.name}"