# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-04

### Added

- `BettingEProcess`: anytime-valid one-sided and two-sided tests for the mean
  of bounded observations, with the approximate GRAPA betting rule.
- `EmpiricalBernsteinCS` and `BettingCS`: time-uniform confidence sequences
  for bounded means.
- `sequential_mean_test` and `PairedDifferenceEProcess` for batch analysis and
  paired comparisons with a reference model.
- `SubgroupMonitor`: per-subgroup monitoring of sensitivity, specificity,
  predictive values, accuracy and error rates with Bonferroni or e-BH
  multiplicity control.
- `ebh`, `bonferroni_evalues` and `merge_evalues` for multiple testing with
  e-values.
- `QuantileDriftDetector`, `MeanShiftDetector` and
  `population_stability_index` for data drift.
- `PerformanceDegradationDetector` and the mixture e-detector
  `ChangeDetector` for performance degradation.
- `AuditTrail` with a SHA-256 hash chain.
- `build_art72_report` (EU AI Act Article 72) and `build_pccp_report` (FDA
  PCCP) with Markdown, HTML and JSON output and a bundled JSON schema.
- `anywatch report` command line interface.
- Synthetic data generators in `anywatch.datasets`.

[Unreleased]: https://github.com/yunusimanov/anywatch/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/yunusimanov/anywatch/releases/tag/v0.1.0
