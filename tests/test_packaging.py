import ast
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ("schemas", "body_engine", "subcortical", "bridge", "cortical", "memory", "runtime")


def test_simulator_lives_under_one_cogsim_package() -> None:
    assert importlib.util.find_spec("cogsim.schemas") is not None
    for name in LEGACY:
        assert not (ROOT / "src" / name).exists(), f"src/{name} must live under src/cogsim/"


def test_no_sys_path_manipulation_in_evals_or_src() -> None:
    for path in [*ROOT.joinpath("evals").rglob("*.py"), *ROOT.joinpath("src").rglob("*.py")]:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and node.attr == "path":
                value = node.value
                assert not (isinstance(value, ast.Name) and value.id == "sys"), path


def test_no_legacy_top_level_imports() -> None:
    for path in [*ROOT.joinpath("evals").rglob("*.py"), *ROOT.joinpath("tests").rglob("*.py")]:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                assert node.module.split(".")[0] not in LEGACY, (path, node.module)
