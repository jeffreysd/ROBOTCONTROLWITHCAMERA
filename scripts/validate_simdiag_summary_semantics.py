#!/usr/bin/env python3

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

REQUIRED_COLUMNS = ("attempted", "skipped", "total", "pass", "fail")


@dataclass
class Violation:
    csv_path: Path
    row_index: int
    case_name: str
    test_name: str
    message: str


def parse_count(
    value: str,
    *,
    field: str,
    csv_path: Path,
    row_index: int,
    case_name: str,
    test_name: str,
    violations: list[Violation],
) -> int | None:
    text = (value or "").strip()
    if text == "":
        violations.append(
            Violation(
                csv_path=csv_path,
                row_index=row_index,
                case_name=case_name,
                test_name=test_name,
                message=f"missing `{field}`",
            )
        )
        return None
    try:
        if "." in text or "e" in text.lower():
            parsed = float(text)
            if not parsed.is_integer():
                raise ValueError("non-integer float")
            return int(parsed)
        return int(text)
    except ValueError:
        violations.append(
            Violation(
                csv_path=csv_path,
                row_index=row_index,
                case_name=case_name,
                test_name=test_name,
                message=f"invalid integer for `{field}`: {text!r}",
            )
        )
        return None


def validate_csv(path: Path) -> tuple[int, list[Violation]]:
    violations: list[Violation] = []
    checked_rows = 0

    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames or []
        missing_cols = [name for name in REQUIRED_COLUMNS if name not in columns]
        if missing_cols:
            violations.append(
                Violation(
                    csv_path=path,
                    row_index=1,
                    case_name="",
                    test_name="",
                    message=f"missing required columns: {', '.join(missing_cols)}",
                )
            )
            return checked_rows, violations

        for row_num, row in enumerate(reader, start=2):
            case_name = (row.get("case_name", "") or "").strip()
            test_name = (row.get("test_name", "") or "").strip()
            checked_rows += 1

            attempted = parse_count(
                row.get("attempted", ""),
                field="attempted",
                csv_path=path,
                row_index=row_num,
                case_name=case_name,
                test_name=test_name,
                violations=violations,
            )
            skipped = parse_count(
                row.get("skipped", ""),
                field="skipped",
                csv_path=path,
                row_index=row_num,
                case_name=case_name,
                test_name=test_name,
                violations=violations,
            )
            total = parse_count(
                row.get("total", ""),
                field="total",
                csv_path=path,
                row_index=row_num,
                case_name=case_name,
                test_name=test_name,
                violations=violations,
            )
            passed = parse_count(
                row.get("pass", ""),
                field="pass",
                csv_path=path,
                row_index=row_num,
                case_name=case_name,
                test_name=test_name,
                violations=violations,
            )
            failed = parse_count(
                row.get("fail", ""),
                field="fail",
                csv_path=path,
                row_index=row_num,
                case_name=case_name,
                test_name=test_name,
                violations=violations,
            )

            if None in (attempted, skipped, total, passed, failed):
                continue

            assert attempted is not None
            assert skipped is not None
            assert total is not None
            assert passed is not None
            assert failed is not None

            if min(attempted, skipped, total, passed, failed) < 0:
                violations.append(
                    Violation(
                        csv_path=path,
                        row_index=row_num,
                        case_name=case_name,
                        test_name=test_name,
                        message=(
                            f"negative counter values: attempted={attempted}, skipped={skipped}, "
                            f"total={total}, pass={passed}, fail={failed}"
                        ),
                    )
                )
                continue

            if attempted != total + skipped:
                violations.append(
                    Violation(
                        csv_path=path,
                        row_index=row_num,
                        case_name=case_name,
                        test_name=test_name,
                        message=(
                            f"expected attempted == total + skipped, got "
                            f"{attempted} != {total} + {skipped}"
                        ),
                    )
                )
            if total != passed + failed:
                violations.append(
                    Violation(
                        csv_path=path,
                        row_index=row_num,
                        case_name=case_name,
                        test_name=test_name,
                        message=f"expected total == pass + fail, got {total} != {passed} + {failed}",
                    )
                )

    return checked_rows, violations


def resolve_csv_files(inputs: Iterable[str], pattern: str) -> list[Path]:
    files: list[Path] = []
    seen: set[Path] = set()
    for raw in inputs:
        path = Path(raw)
        if path.is_dir():
            matches = sorted(path.rglob(pattern))
            for match in matches:
                if match.is_file():
                    resolved = match.resolve()
                    if resolved not in seen:
                        seen.add(resolved)
                        files.append(match)
        elif path.is_file():
            resolved = path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                files.append(path)
    return files


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Validate simdiag summary counter semantics. "
            "Rules: attempted = total + skipped, total = pass + fail."
        )
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="CSV files or directories. Directories are searched recursively by --pattern.",
    )
    parser.add_argument(
        "--pattern",
        default="simdiag_summary.csv",
        help="Glob pattern used when an input is a directory (default: simdiag_summary.csv).",
    )
    parser.add_argument(
        "--allow-no-files",
        action="store_true",
        help="Return success when no files are found.",
    )
    args = parser.parse_args()

    files = resolve_csv_files(args.inputs, args.pattern)
    if not files:
        if args.allow_no_files:
            print("[INFO] No matching CSV files found.")
            return 0
        print("[ERROR] No matching CSV files found.", file=sys.stderr)
        return 2

    total_rows = 0
    all_violations: list[Violation] = []
    for path in files:
        checked_rows, violations = validate_csv(path)
        total_rows += checked_rows
        all_violations.extend(violations)
        if violations:
            print(f"[FAIL] {path}: rows={checked_rows}, violations={len(violations)}")
        else:
            print(f"[OK] {path}: rows={checked_rows}")

    if all_violations:
        print("")
        print("[DETAIL] Violations:")
        for v in all_violations:
            label = f"{v.case_name}/{v.test_name}".strip("/")
            if not label:
                label = "-"
            print(f"  - {v.csv_path}:{v.row_index} [{label}] {v.message}")
        return 2

    print(f"[PASS] Checked {len(files)} file(s), {total_rows} row(s), no violations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
