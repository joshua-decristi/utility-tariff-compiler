# ADR-001: `RateProgram` IR v0

Status: provisional, built with the single-call baselines (2026-12-01). `IR_VERSION = "0.1"`, `IMPORTER_VERSION = "urdb-ir-0.1"`.
JSON Schema: `docs/ir/rate-program-v0.schema.json` (`uv run utc ir-schema --write`; a test fails if it drifts).

## Decision

The compile target is the URDB-expressible subset, typed with Pydantic, with provenance on every number, a charge
class on every number, period **rules** instead of 12×24 matrices, and lists for assumptions and unsupported
features. No arbitrary code. Code: `src/tariff_compiler/ir/`.

| Part               | Shape                                                                                                                                | Why                                                                                                             |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------- |
| Seasons            | `{name, months: [1..12]}`; V1: they partition the year                                                                               | months are what URDB rows index                                                                                 |
| Period rules       | `{period, season, daytypes, hours: [start, end)}`; `start > end` wraps past midnight; `[0, 24]` is all day; several rules per period | the model writes rules; `ir/expand.py` alone decides the period of every (daytype, month, hour) cell            |
| Energy, TOU demand | `[{period, tiers}]`, each component with its own period names (they may share names)                                                 | URDB energy and demand schedules can differ; a common refinement would change TOU demand bills (max per period) |
| Flat demand        | `[{seasons: [names], tiers}]`; a season in no entry has no flat charge (P adds a zero period)                                        | URDB `flatdemandmonths` is month-based                                                                          |
| Tier               | `{max: Constant                                                                                                                      | null, prices: [Constant]}`; `max` cumulative per month, null on the last tier                                   | URDB convention            |
| Constant           | `{value, unit, charge_class = "base", provenance}`                                                                                   | every scored number can be traced to the document                                                               |
| Units              | `$/kWh ¢/kWh $/kW ¢/kW kWh kW $/month $/day $/year ¢/month ¢/day ¢/year`                                                             | the canonicalization list, in URDB's strings                                                                    |
| Provenance         | `{spans: [{page, quote, char_start?, char_end?}], op: identity                                                                       | sum                                                                                                             | unit_conversion, source?}` | offsets are optional because V2 locates the quote itself |
| Meta               | utility EIA ID, schedule code, variant keys, sector, document sha256                                                                 | filled from the instance descriptor, never from a model (a `meta` in a reply is dropped)                        |

**V0** is `RateProgram.model_validate`: unknown fields refused, numbers must be finite JSON numbers (no strings or
booleans), size caps on every list (48 periods per component and 1,152 rules, above the largest working URDB record:
35 periods). A program with no component fails V0. Everything semantic is **V1** (`verify/v1.py`).

## Projection P and the one scoring path

`ir/project.py` only re-shapes: it emits URDB fields in the units the IR states (`fixedchargeunits`,
`minchargeunits`, a tier's `"currency": "¢"`) and calls the pinned `canon.canonicalize`, the same code the raw URDB leg
uses; it never converts a number. A tier price, the fixed charge and the minimum charge are each the sum of their
`base` constants (the base convention: only base charges are scored), which must share one unit; other classes are dropped, as `adj` is.
P refuses (`ProjectionError`) rules that do not give one period per cell, unknown seasons, mixed units and units
that do not fit the field.

## Importer and drop report

`ir/importer.py`: months with identical rows in every schedule form one season; each row becomes one rule per
maximal run (a run through midnight is one wrapping rule); weekday and weekend share rules when their rows match.
Every URDB period keeps its index (`E<i>`, `D<i>`), used or not, so P rebuilds the same structure and the canonical
programs are equal, not just the bills. URDB `adj` becomes an `adjustment` constant. The drop report uses the benchmark
build's lossy detector's vocabulary (`ratchet`, `coincident_demand`, `reactive_power`, `energy_unit:*`, `demand_unit:*`,
`demandrateunit:*`, `flatdemandunit:*`, `fixed_unit:*`, `min_unit:*`) and is complete even for a malformed record.

Round trip (`uv run utc roundtrip`, `runs/m3/roundtrip.json`): 113/113 dev GT-R records identical (canonical
programs equal and bills equal on every panel profile and probe, each leg simulated separately); all 4,472 working
records: 3,400 identical, 1,068 lossy, 4 not scorable on the raw leg (3 malformed, 1 non-padable), 0 unexplained;
drop report = lossy detector on 4,472/4,472.

## Consequences and open points

- Holidays cannot be expressed (no daytype for them): `unsupported` note only.
- Imported constants carry `provenance.source = "urdb:<label>#<JSON pointer>"` and no page spans. The IR mutation
  library needs the importer's page provenance; attaching spans from the GT-R match is left to that library's work.
- `prereg/hashes.json` still says `importer_version: null` (the pin predates the importer); the version is recorded
  in `runs/m3/roundtrip.json` and the dev-run plan.
