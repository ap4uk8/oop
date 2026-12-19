"""Run an Iris classification experiment and save the JSON report."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from experiment import MODEL_FACTORIES, ExperimentConfig, run_experiment


def test_fraction(value: str) -> float:
    fraction = float(value)
    if not 0 < fraction < 1:
        raise argparse.ArgumentTypeError("must be a fraction between 0 and 1")
    return fraction


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_FACTORIES, default=ExperimentConfig.model)
    parser.add_argument("--test-size", type=test_fraction, default=ExperimentConfig.test_size)
    parser.add_argument("--random-state", type=int, default=ExperimentConfig.random_state)
    parser.add_argument("--output", type=Path, default=Path("result.json"))
    args = parser.parse_args(argv)

    config = ExperimentConfig(args.model, args.test_size, args.random_state)
    report = {
        "config": {"dataset": "iris", **asdict(config)},
        "metric": "accuracy",
        "value": None,
        "status": "error",
    }
    try:
        report["value"] = run_experiment(config)
        report["status"] = "success"
    except ValueError as exc:
        report["error"] = str(exc)

    try:
        save_report(args.output, serialize(report))
    except OSError as exc:
        report["status"] = "error"
        report["output_error"] = str(exc)
    if report["status"] == "error":
        print(serialize(report), end="", file=sys.stderr)
        return 1
    print(serialize(report), end="")
    return 0


def serialize(report: dict) -> str:
    return json.dumps(report, ensure_ascii=False, indent=2) + "\n"


def save_report(output: Path, contents: str) -> None:
    with TemporaryDirectory(dir=output.parent, prefix=".iris-report-") as directory:
        temporary_file = Path(directory) / "report.json"
        temporary_file.write_text(contents, encoding="utf-8")
        temporary_file.replace(output)


if __name__ == "__main__":
    raise SystemExit(main())
