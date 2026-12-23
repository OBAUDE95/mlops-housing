"""
Stage 4 quality gate.

Reads the model's scores and checks them against the rules in config.yaml.
  - If every rule passes: writes the decision and finishes normally.
  - If any rule fails:   writes the decision, then exits with an error,
                          which stops the DVC pipeline (and CI in Stage 6).

Run from the project folder with:
    python -m mlops_housing.evaluate
"""

import json
import logging
import sys
from pathlib import Path

from mlops_housing.config import load_config

log = logging.getLogger(__name__)


def main() -> None:
    cfg = load_config()
    rules = cfg["evaluation"]                        # the "evaluation" group from config.yaml

    # Read the scores the train stage saved
    metrics = json.loads(Path(cfg["metrics_path"]).read_text())
    log.info("Checking metrics: %s", metrics)

    # Check each rule. Each entry: (rule name, did it pass?, explanation)
    checks = [
        ("min_r2", metrics["r2"] >= rules["min_r2"],
         f"r2 {metrics['r2']} must be >= {rules['min_r2']}"),
        ("max_rmse", metrics["rmse"] <= rules["max_rmse"],
         f"rmse {metrics['rmse']} must be <= {rules['max_rmse']}"),
    ]

    # Log every result, so you can see exactly which rule passed or failed
    for name, passed, detail in checks:
        if passed:
            log.info("PASS %s: %s", name, detail)
        else:
            log.warning("FAIL %s: %s", name, detail)

    # The model passes only if EVERY check passed
    all_passed = all(passed for _, passed, _ in checks)

    # Save the decision as a file, so it's recorded and versioned
    decision = {
        "passed": all_passed,
        "checks": {name: passed for name, passed, _ in checks},
    }
    out = Path(rules["output_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(decision, indent=2))

    if not all_passed:
        log.error("Quality gate FAILED: this model must not be shipped.")
        # Exit with a non-zero code: the "I failed" signal DVC and CI listen for
        sys.exit(1)

    log.info("Quality gate PASSED: model approved.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()