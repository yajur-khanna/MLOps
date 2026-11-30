"""Compare the three retraining policies on 2012, quietly (no ELK logs): weighted, uniform and never.

The evidence for the retraining choice in the README: the same data, the same first model and the same trigger, so
only the policy differs.

    python src/compare_policies.py      # prints a table, writes outputs/policy_comparison.json
"""

from __future__ import annotations

import json
from dataclasses import replace

from jsonlog import get_logger
from pipeline import POLICIES, Settings, run


def main() -> None:
    base = Settings()
    quiet = get_logger("quiet", None, stream="none", console=False)
    results = {}
    for policy in POLICIES:
        summary = run(replace(base, policy=policy, log_dir=None, model_dir=None, sleep_seconds=0), quiet, quiet)
        results[policy] = {k: summary[k] for k in ("mae_2012", "retrains", "final_model_version", "alerts")}
    print(f"{'policy':10} {'2012 MAE':>9} {'retrains':>9}   alerts")
    for policy, r in results.items():
        print(f"{policy:10} {r['mae_2012']:>9} {r['retrains']:>9}   {r['alerts']}")
    if base.output_dir:
        base.output_dir.mkdir(parents=True, exist_ok=True)
        (base.output_dir / "policy_comparison.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
