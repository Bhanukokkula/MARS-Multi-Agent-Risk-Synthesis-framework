"""MARS evaluation harness: backtesting, metrics, and ablations.

Nothing in this package invents events, outcome labels, or result numbers.
All metrics are computed from `BacktestResult`s produced by actually running
`mars.orchestrator.graph.run_mars` against events in `eval/events.json`.
"""
