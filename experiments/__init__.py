from .matrix import generate, MatrixSpec, MATRIX_COLUMNS, row_to_config_dict
from .runner import run_single, run_matrix
from .aggregate import collect_runs, summarise, write_summaries
from .stats import (
    welch,
    cohens_d,
    wilcoxon_unpaired,
    compare_quantum_vs_classical,
    ComparisonResult,
)

__all__ = [
    "generate",
    "MatrixSpec",
    "MATRIX_COLUMNS",
    "row_to_config_dict",
    "run_single",
    "run_matrix",
    "collect_runs",
    "summarise",
    "write_summaries",
    "welch",
    "cohens_d",
    "wilcoxon_unpaired",
    "compare_quantum_vs_classical",
    "ComparisonResult",
]
