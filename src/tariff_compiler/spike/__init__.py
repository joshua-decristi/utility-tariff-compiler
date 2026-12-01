"""Phase 0 spike (spec §19.2 P0.5-P0.7 under hillclimb v6 §2.2): prompt, runner, parser, scoring, go/no-go.

The spike's output contract is URDB-shaped JSON with a citation {page, quote} for every scored number. It is a
different contract from the MVP's ``RateProgram`` IR (spec §7.1), on purpose: Phase 0 scores in URDB-JSON space.
"""
