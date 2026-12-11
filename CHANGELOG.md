# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Let `write_values_tex` share one LaTeX value list across files and optionally
  report undefined keys or conflicting duplicate values as LaTeX errors.

### Changed

- Escape spaces and LaTeX special characters in `write_values_tex` by default.
  Use `raw=True` for values containing intentional LaTeX markup. Keys must
  contain only ASCII letters, digits, underscores, and `.:/+-`.

### Fixed

- Replace generated LaTeX value files atomically so interrupted writes leave
  the previous file intact.

## [0.2.5] - 2026-08-24

### Fixed

- Return independent deep copies from `ConfigRegistry.get`, preventing callers
  from mutating cached configurations and affecting later results.

## [0.2.4] - 2026-08-13

### Added

- Add typed Slurm job, array, script-generation, and submission helpers in
  `py_tools.cluster`.

## [0.2.3] - 2026-08-10

### Added

- Add an optional, versioned canonical schema for loading and combining
  loan-level HMDA data from 1990 onward.

## [0.2.2] - 2026-08-07

### Added

- Add dataframe normalization and validation utilities under `py_tools.data`.
- Add HMDA LAR download, conversion, loading, and command-line workflows.
- Add tests for the HMDA and Zillow dataset managers.

### Changed

- Expand HMDA source selection and integer-column handling.
- Update the Zillow data manager's vintage, geography, caching, and raw-file
  handling.

## [0.2.1] - 2026-08-04

### Added

- Add direct downloads of current FHFA raw source files for county, ZIP3,
  state, and ZIP5 house price index datasets.
- Add direct downloads of raw IRS ZIP-code and county tax-statistics archives,
  with supported-year validation and compatibility with existing loaders.

## [0.2.0] - 2026-07-18

### Added

- Add weighted-sum output to `collapse` and `Collapser.get_data` through the
  `as_sum` option.
- Expand regression-table generation with inferred variable names, custom
  variable and statistic labels, significance stars, observation counts, and
  direct LaTeX file output.
- Add `multi_regression_table` for aligning and displaying results from several
  regression specifications.
- Add absorbed fixed effects and configurable robust covariance estimators to
  regression helpers, including weighted formula regressions and local
  projections.
- Add hatching options to `double_hist` and a `figsize` option to `binscatter`.
- Add annual ZIP5 and annual ZIP3 support to the FHFA dataset loader.
- Add residential mortgage flows to the Financial Accounts dataset mapping.

### Changed

- Store `Collapser` metadata sidecars as JSON. Loading retains a deprecated
  fallback for existing pickle sidecars.
- Store FHFA dataset caches as Parquet instead of pickle and validate supported
  geography/frequency combinations explicitly.
- Add `pyarrow` and `openpyxl` to the `datasets` and `all` dependency extras.
- Configure GitHub Actions to use the Node.js 24 runtime.

### Fixed

- Avoid mutable default arguments in multiquantile collapsing and top-share
  calculations.
- Correct `binscatter` raw-data layering, weight handling, and limit checks.
- Support the current FHFA state-data column names and annual file formats.
- Support CRSP monthly files that provide `MthCalDt` instead of `caldt`.
- Correct the BVAR data-augmentation regular expression.
- Keep robust covariance factors real when numerical calculations produce a
  zero-imaginary complex dtype, preventing RWMC and SMC casting failures.
- Install dataset dependencies in CI so FHFA tests can import `openpyxl`.
- Report the installed package version using the `dgreenwald-py-tools`
  distribution metadata.

## [0.1.0] - 2026-02-22

- Initial packaged release.
