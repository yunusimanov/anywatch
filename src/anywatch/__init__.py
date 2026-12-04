"""anywatch: anytime-valid post-market monitoring for deployed AI systems.

The package is organised in four parts:

* :mod:`anywatch.sequential`: betting e-processes and confidence sequences
  that stay valid however often the data are inspected.
* :mod:`anywatch.subgroups`: per-subgroup performance monitoring with
  multiplicity control.
* :mod:`anywatch.drift`: data drift and performance degradation detectors.
* :mod:`anywatch.reporting`: audit trails and reports structured along the
  EU AI Act Article 72 and the FDA PCCP guidance.
"""

from anywatch._version import __version__
from anywatch.alarms import Alarm, AlarmLog
from anywatch.drift import (
    ChangeDetector,
    MeanShiftDetector,
    PerformanceDegradationDetector,
    QuantileDriftDetector,
    population_stability_index,
)
from anywatch.exceptions import (
    AnywatchError,
    ReportValidationError,
    UnknownGroupError,
    ValidationError,
)
from anywatch.reporting import (
    AuditTrail,
    ModificationProtocol,
    PostMarketMonitoringPlan,
    RegulatoryReport,
    SystemInfo,
    build_art72_report,
    build_pccp_report,
)
from anywatch.sequential import (
    BettingCS,
    BettingEProcess,
    EmpiricalBernsteinCS,
    PairedDifferenceEProcess,
    SequentialTestResult,
    sequential_mean_test,
)
from anywatch.subgroups import (
    ConfusionCounts,
    SubgroupMonitor,
    SubgroupStatus,
    confusion_counts,
    ebh,
    subgroup_metrics,
)

__all__ = [
    "Alarm",
    "AlarmLog",
    "AnywatchError",
    "AuditTrail",
    "BettingCS",
    "BettingEProcess",
    "ChangeDetector",
    "ConfusionCounts",
    "EmpiricalBernsteinCS",
    "MeanShiftDetector",
    "ModificationProtocol",
    "PairedDifferenceEProcess",
    "PerformanceDegradationDetector",
    "PostMarketMonitoringPlan",
    "QuantileDriftDetector",
    "RegulatoryReport",
    "ReportValidationError",
    "SequentialTestResult",
    "SubgroupMonitor",
    "SubgroupStatus",
    "SystemInfo",
    "UnknownGroupError",
    "ValidationError",
    "__version__",
    "build_art72_report",
    "build_pccp_report",
    "confusion_counts",
    "ebh",
    "population_stability_index",
    "sequential_mean_test",
    "subgroup_metrics",
]
