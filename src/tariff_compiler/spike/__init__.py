"""The spike, the first small paid run on dev: prompt, runner, parser, scoring, go/no-go.

The spike's output contract is URDB-shaped JSON with a citation {page, quote} for every scored number. It is a
different contract from the compiler's ``RateProgram`` IR, on purpose: the spike came before the IR and scores in
URDB-JSON space.
"""
