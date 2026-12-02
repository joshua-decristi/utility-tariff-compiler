"""Paid runs: what every run checks before it may start (``preflight``), the run itself (``lifecycle``) and the call
records it leaves (``records``). A run (the P0.5 spike, the M3 dev run, the M4 loop and B2-n) adds its plan check and
its calls; the refusals, the marker, the headroom check and the files are these modules'."""
