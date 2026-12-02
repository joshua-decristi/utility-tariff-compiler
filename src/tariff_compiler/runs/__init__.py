"""Paid runs: what every run checks before it may start (``preflight``), the run itself (``lifecycle``) and the call
records it leaves (``records``). A run (the spike, the single-call baselines, the repair loop and B2-n) adds its plan
check and its calls; the refusals, the marker, the headroom check and the files are these modules'."""
