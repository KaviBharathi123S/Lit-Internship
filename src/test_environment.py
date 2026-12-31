"""Fresh-machine environment and dataset readiness check for EdgeSentinel."""

from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

MIN_PYTHON = (3, 9)

REQUIRED_PACKAGES = (
    ("cv2", "opencv-python-headless"),
    ("numpy", "numpy"),
    ("onnxruntime", "onnxruntime"),
    ("yaml", "pyyaml"),
    ("pytest", "pytest"),
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("httpx", "httpx"),
)

REQUIRED_FILES = (
    "configs/edgesentinel.yaml",
    "schemas/zone_event.schema.json",
    "schemas/sample_zone_event.json",
    "datasets/prepared_dataset/data.yaml",
    "datasets/phase1_clean/data.yaml",
    "datasets/phase1_clean/classes.txt",
)

REQUIRED_NONEMPTY_DIRS = (
    "datasets/prepared_dataset/images/train",
    "datasets/prepared_dataset/images/val",
    "datasets/prepared_dataset/labels/train",
    "datasets/prepared_dataset/labels/val",
    "datasets/phase1_clean/images",
    "datasets/phase1_clean/labels",
)


@dataclass
class CheckResult:
    """Represents the outcome of a single environment check."""

    name: str
    passed: bool
    detail: str


def check_python_version() -> CheckResult:
    """Verify the active Python interpreter meets the minimum version."""
    current = sys.version_info[:3]
    passed = current >= MIN_PYTHON
    version_str = ".".join(map(str, current))
    min_str = ".".join(map(str, MIN_PYTHON))
    detail = f"Python {version_str} (requires >= {min_str})"
    return CheckResult("python_version", passed, detail)


def check_packages() -> list[CheckResult]:
    """Verify required runtime and test packages can be imported."""
    results: list[CheckResult] = []
    for module_name, package_name in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(module_name)
            version = getattr(mod, "__version__", "unknown")
            results.append(
                CheckResult(f"import:{module_name}", True, f"{package_name} ({version})")
            )
        except Exception as exc:
            results.append(
                CheckResult(
                    f"import:{module_name}",
                    False,
                    f"Failed to import {package_name}: {exc}",
                )
            )
    return results


def is_portable_dataset_path(path_value: object) -> bool:
    """Return True if a YAML dataset path is relative and free of Windows drive prefixes."""
    if not isinstance(path_value, str) or not path_value.strip():
        return False
    win_path = PureWindowsPath(path_value)
    posix_path = PurePosixPath(path_value)
    return not win_path.is_absolute() and not win_path.drive and not posix_path.is_absolute()


def check_repository_datasets(repo_root: Path) -> list[CheckResult]:
    """Verify required dataset configs and non-empty image/label directories exist."""
    results: list[CheckResult] = []

    for rel_path in REQUIRED_FILES:
        target = repo_root / rel_path
        if not target.is_file():
            results.append(CheckResult(f"file:{rel_path}", False, f"Missing file: {target}"))
            continue
        if rel_path.endswith(".yaml"):
            try:
                import yaml

                cfg = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
            except Exception as exc:
                results.append(CheckResult(f"file:{rel_path}", False, f"Cannot parse YAML: {exc}"))
                continue
            if rel_path.startswith("datasets/"):
                dataset_path = cfg.get("path")
                if not is_portable_dataset_path(dataset_path):
                    results.append(
                        CheckResult(
                            f"file:{rel_path}",
                            False,
                            f"Non-portable dataset path in YAML: {dataset_path!r}",
                        )
                    )
                    continue
        results.append(CheckResult(f"file:{rel_path}", True, "Present and valid"))

    for rel_dir in REQUIRED_NONEMPTY_DIRS:
        target_dir = repo_root / rel_dir
        if not target_dir.is_dir():
            results.append(CheckResult(f"dir:{rel_dir}", False, f"Missing directory: {target_dir}"))
            continue
        file_count = sum(1 for item in target_dir.iterdir() if item.is_file())
        results.append(
            CheckResult(
                f"dir:{rel_dir}",
                file_count > 0,
                f"{file_count} files" if file_count > 0 else "Directory is empty",
            )
        )

    return results


def run_environment_checks(repo_root: Path | None = None) -> list[CheckResult]:
    """Run all environment and repository readiness checks and return results."""
    root = repo_root or Path(__file__).resolve().parent.parent
    results = [check_python_version()]
    results.extend(check_packages())
    results.extend(check_repository_datasets(root))
    return results


def main(repo_root: Path | None = None) -> int:
    """Print environment diagnostics and return 0 if all checks pass, else 1."""
    results = run_environment_checks(repo_root)
    print("==================================================")
    print("        EdgeSentinel Environment Verification      ")
    print("==================================================")
    for item in results:
        status = "PASS" if item.passed else "FAIL"
        print(f"[{status}] {item.name}: {item.detail}")
    print("==================================================")

    failed = [item for item in results if not item.passed]
    if failed:
        print(f"Environment check FAILED ({len(failed)} issue(s)).")
        return 1

    print(f"Environment check PASSED ({len(results)}/{len(results)} checks).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
