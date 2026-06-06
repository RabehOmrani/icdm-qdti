"""Command-line interface for the qdti framework.

Subcommands
-----------
generate-matrix  Write the paper's run matrix CSV to disk.
run-single       Train-and-evaluate one configuration.
run-matrix       Execute every row of a matrix CSV, with resume support.
aggregate        Walk a runs directory and build summary CSVs.
plot             Generate the full figure suite from a runs directory.
stats            Run the paired quantum-vs-classical statistical tests.
smoke-test       Verify the full pipeline on a tiny synthetic dataset.

Every subcommand takes ``--help`` to print its own arguments.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _cmd_generate_matrix(args) -> int:
    from qdti.experiments.matrix import MatrixSpec, generate

    spec = MatrixSpec()
    rows = generate(spec=spec, out_path=args.out)
    print(f"[generate-matrix] wrote {len(rows)} rows to {args.out}")
    return 0


def _cmd_run_single(args) -> int:
    from qdti.experiments.runner import run_single
    from qdti.utils.config import RunConfig, load_yaml

    cfg_dict = load_yaml(args.config)
    cfg = RunConfig.from_dict(cfg_dict)
    dataset_csvs = {"davis": args.davis, "kiba": args.kiba}
    summary = run_single(cfg, data_dir=args.data_dir, dataset_csvs=dataset_csvs,
                         verbose=True)
    print("[run-single] metrics:", summary["metrics"])
    return 0


def _cmd_run_matrix(args) -> int:
    from qdti.experiments.runner import run_matrix

    overrides = {}
    if args.max_epochs is not None:
        overrides["max_epochs"] = int(args.max_epochs)
    dataset_csvs = {"davis": args.davis, "kiba": args.kiba}

    filt = None
    if args.family is not None:
        wanted = args.family
        filt = lambda row, w=wanted: row.get("family") == w

    summaries = run_matrix(
        matrix_csv=args.matrix,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        dataset_csvs=dataset_csvs,
        filter_fn=filt,
        base_overrides=overrides,
        verbose=True,
    )
    print(f"[run-matrix] completed {len(summaries)} runs")
    return 0


def _cmd_aggregate(args) -> int:
    from qdti.experiments.aggregate import collect_runs, write_summaries

    df = collect_runs(args.runs_dir)
    paths = write_summaries(df, args.out_dir)
    print(f"[aggregate] {len(df)} runs aggregated")
    for k, v in paths.items():
        print(f"  {k}: {v}")
    return 0


def _cmd_plot(args) -> int:
    from qdti.visualization.plots import plot_all

    plot_all(runs_dir=args.runs_dir, out_dir=args.out_dir, metric=args.metric)
    print(f"[plot] figures written to {args.out_dir}")
    return 0


def _cmd_stats(args) -> int:
    from qdti.experiments.aggregate import collect_runs
    from qdti.experiments.stats import compare_quantum_vs_classical

    df = collect_runs(args.runs_dir)
    out = compare_quantum_vs_classical(df, metric=args.metric)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    print(f"[stats] {len(out)} pairwise comparisons -> {args.out_csv}")
    return 0


def _cmd_smoke_test(args) -> int:
    from qdti.scripts.smoke_test import main as smoke_main

    return int(smoke_main(args))


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="qdti", description="Quantum-enhanced DTI framework.")
    sub = p.add_subparsers(dest="command", required=True)

    # generate-matrix
    s = sub.add_parser("generate-matrix", help="Emit the paper's run matrix CSV.")
    s.add_argument("--out", default="./run_matrix.csv")
    s.set_defaults(func=_cmd_generate_matrix)

    # run-single
    s = sub.add_parser("run-single", help="Train-and-evaluate one configuration.")
    s.add_argument("--config", required=True, help="Path to a RunConfig YAML.")
    s.add_argument("--data-dir", default="./data_cache")
    s.add_argument("--davis", default="./davis_all.csv")
    s.add_argument("--kiba", default="./kiba_all.csv")
    s.set_defaults(func=_cmd_run_single)

    # run-matrix
    s = sub.add_parser("run-matrix", help="Execute a matrix CSV end-to-end.")
    s.add_argument("--matrix", required=True)
    s.add_argument("--data-dir", default="./data_cache")
    s.add_argument("--output-dir", default="./runs")
    s.add_argument("--davis", default="./davis_all.csv")
    s.add_argument("--kiba", default="./kiba_all.csv")
    s.add_argument("--family", default=None,
                   help="Only run rows whose 'family' column matches this value "
                        "(main | qubit_depth | encoding).")
    s.add_argument("--max-epochs", default=None,
                   help="Override max_epochs for every run (useful for quick sweeps).")
    s.set_defaults(func=_cmd_run_matrix)

    # aggregate
    s = sub.add_parser("aggregate", help="Collect metrics.json across a runs dir.")
    s.add_argument("--runs-dir", default="./runs")
    s.add_argument("--out-dir", default="./analysis")
    s.set_defaults(func=_cmd_aggregate)

    # plot
    s = sub.add_parser("plot", help="Generate the figure suite.")
    s.add_argument("--runs-dir", default="./runs")
    s.add_argument("--out-dir", default="./figures")
    s.add_argument("--metric", default="test_ci")
    s.set_defaults(func=_cmd_plot)

    # stats
    s = sub.add_parser("stats", help="Paired quantum-vs-classical tests.")
    s.add_argument("--runs-dir", default="./runs")
    s.add_argument("--out-csv", default="./analysis/stats.csv")
    s.add_argument("--metric", default="test_ci")
    s.set_defaults(func=_cmd_stats)

    # smoke-test
    s = sub.add_parser("smoke-test", help="End-to-end sanity check on a tiny synthetic dataset.")
    s.add_argument("--output-dir", default="./smoke_runs")
    s.set_defaults(func=_cmd_smoke_test)

    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
