# ADR-004: PySAM conventions, padding, unit canonicalization, probes; divergence list

- Status: accepted with the label sensitivity test (2026-12-01). URDB-JSON space only; the IR leg came later (ADR-001).
- Code: `engine/canon.py`, `engine/pysam_worker.py`, `engine/engine.py`, `engine/contract.py`, `engine/mutate.py`, `engine/sensitivity.py`

## Rule

"PySAM/URDB conventions define the bill." Both sides of every comparison go through the same steps:
`canonicalize` (P + unit canonicalization + padding) → `to_pysam_rates` → `Utilityrate5` in a subprocess.
Divergences we find are listed below, not adjudicated.

## Canonicalization (both sides)

| Item            | Rule                                                                                                                                                                                                                                                                                                                                            |
| --------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Base convention | Score `rate` only. `adj` (riders/adjustments, present on most records) and `sell` are dropped. PySAM's own `URDBv8_to_ElectricityRates` adds `adj` to `rate`, so we do not call it. `to_pysam_rates` builds the inputs directly                                                                                                                 |
| Fixed charge    | `$/day` × 365/12, `$/year` / 12, `¢/…` × 0.01. Any other or missing unit with a nonzero value → lossy                                                                                                                                                                                                                                           |
| Minimum charge  | `$/month`, `$/day` (× 365/12), `¢/…`. `$/year` (annual minimum) → **lossy**: converting it to a monthly minimum would change semantics                                                                                                                                                                                                          |
| Energy          | Unit must be `kWh`. `kWh/kW`, `kWh daily`, `kWh/kVA`, `kWh/hp` → lossy (hours-use / daily tiers). Candidates may mark cents with `"currency": "¢"`                                                                                                                                                                                              |
| Demand          | Unit must be `kW` (TOU and flat). `kVA`, `hp`, `kW daily` → lossy. Ratchets (`lookback*`), coincident demand, reactive power → lossy                                                                                                                                                                                                            |
| Padding         | (1) Every period gets the same tier count; the last tier is duplicated. (2) A period whose tiers all share one price adopts the breakpoints of the multi-price periods it shares a month with (bill-neutral). (3) Two multi-price periods in one month with different breakpoints → `non_padable` (harmonizing them would be a semantic choice) |

The benchmark build's lossy detector (`canon.lossy_reasons`) is the same function canonicalization uses. The IR
importer's drop report must agree with it, and any disagreement is a bug.

## PySAM behaviour observed (VERIFIED in this repo, PySAM 7.1.1)

1. `Utilityrate5` refuses unequal tier counts across periods ("All periods must have the same number of tiers") and
   unequal tier maxima within a month ("Tiers should have the same Max. Usage across Periods in the same month").
2. Under TOU, tier maxima apply to the month's **total** kWh, which is then split across periods
   (`test_padding_is_bill_neutral...`).
3. The calendar starts on a **Monday** (8760 h, no leap day). This matches AMY2018, so day 0 = 2018-01-01.
4. With `gen = 0` the monthly bill is `year1_monthly_utility_bill_w_sys` = fixed + energy + demand, floored by the
   minimum. A hand-computed PNM 1A bill matches to 1e-6 (`test_pysam_bills_match_hand_computed_pnm_1a`).
5. `URDBv8_to_ElectricityRates` mutates its input in place: schedules are incremented. It also adds `adj` and prints
   a notice for ratchets. These are the reasons we build inputs ourselves.
6. A single run takes about 1.3 ms of worker time. The subprocess round trip dominates small batches.

## Contract details beyond the scoring contract's written rule

- Panel ε uses the **larger** of the two bills (ε = max(0.5% × max(|b_gt|, |b_cand|), $0.50)), so the relation is
  symmetric, like ε_d.
- |Δp|_min = min(smallest nonzero adjacent price gap, **4% × smallest nonzero price**). The second term lets a
  just-material value error on a program with no gaps (flat price) be resolved at the 4× margin. Without it, the
  rung would default to 5 kWh and miss a 5% price error. This is covered by a test.
- Hour probes spread the rung's kWh over the month's days of the probed daytype, at the probed hour, in all 12
  months, in one annual simulation. Probe hours = both sides of every boundary in the energy _and_ demand schedules
  of either program, plus a baseline probe at weekday 12:00.
- Tier probes: every month's total is scaled to B ± δ (δ = rung; the lower end is floored at B/2), and the probe
  compares bill(B + δ) − bill(B − δ).
- Demand probes: on the first day of each daytype in each month, the load at the probe hour is raised to the
  month's peak + the kW rung. Probe hours: both sides of every demand-schedule boundary of either program, one
  hour for each (daytype, demand period) used by either program (the period's first hour in its first month, so a
  weekend-only period gets a weekend spike), and weekday 12:00.
- Hour boundaries have one definition, `canon.hour_boundaries` (row[h] != row[h − 1], hour 0 included when the day
  wraps), shared by the presence check, the TOU mutants and the probes.
- Scoring entry point: `contract.score` = the bill comparison (`compare`) plus the contract's materiality rule. A nonzero
  difference with every price within 4.0% relative and fixed/minimum within $0.50/month is scored correct and
  flagged `bill_immaterial` (counted); the verdict's ratios still report what the bills said. The label
  sensitivity test calls `compare` directly: the sensitivity test excludes immaterial mutants from its denominator, and an identity
  re-encoding must pass on its bills, not on the materiality rule.
- Profiles are scaled into URDB applicability ranges (peak kW, monthly kWh) when listed: 0.9 × max or 1.1 × min.
- Probe base = the sector's first panel profile (pre-registered): `res-single-family-2A` / `com-smalloffice-2A`.

## Panels (VERIFIED sources; `bench-v0/panels_manifest.json`)

ResStock 2024 AMY2018 r2 and ComStock 2024 AMY2018 r2 climate-zone aggregates (2A, 5A), normalized to one
dwelling unit (ResStock `units_represented`) or a typical floor area (ComStock: small office 5k ft², standalone retail
25k, warehouse 50k, quick-service restaurant 2.5k). Residential EV variants add a **synthetic** uncontrolled
evening L2 charging overlay of about 2.6 MWh/yr, because the ResStock baseline has no EV end use. **Deviation:** the
design asks for ResStock EV profiles.

## Known limitations (found by the sensitivity test)

- A breakpoint moved by less than the rung changes the tier-probe differential by about (move × gap). That can fall
  inside the 1% relative tolerance of a 2δ-kWh differential. Example: 1380.27 → nearby on-page number, 5.7%
  gap, disagreement 0.72. Such mutants count against the 95% threshold; they are not excluded.
- The bill comparison alone is stricter than the materiality threshold: a 3% price error is usually outside the
  panel ε. Since an early fix, `score` applies the materiality rule (scored correct, flagged `bill_immaterial`), so the
  bills' strictness shows only in the ratios and in the sensitivity summary's `immaterial_labeled_incorrect`.
- In the sensitivity summary, a row without a label (unscorable or engine error) fails its side of the gate: an
  identity re-encoding is not counted correct, and a material mutant is not counted incorrect.

## Deviations from the probe design still open (for the prereg pin, owner to ratify)

1. **No demand-tier probes.** Tier probes cover energy breakpoints only; demand tier maxima (kW) are never probed,
   and `breakpoint_move` mutates energy breakpoints only, so the sensitivity test cannot expose the gap.
2. **The top rung is not capped at the profile's applicability range.** The design asks that the impulse stay inside the
   record's applicability range and that capped cases be logged. Today `capped` means only "the largest ladder rung
   did not reach the 4 × $0.05 margin" (141 sensitivity rows); the impulse itself is not limited.
3. The 4%-of-smallest-price floor on |Δp|_min and the padding "adopt breakpoints" step (both above) go beyond the
   design's text.

- Annual minimum charges and blank-unit fixed charges are treated as lossy (conservative).

## Listed with IR v0 and the verifiers: divergences, not adjudicated

- **Negative adjustments in GT vs V1's non-negative invariant.** URDB `adj` values are negative (credits) on 3 of
  the 113 dev GT-R records (12 constants). The importer keeps them as `adjustment` constants; V1 checks
  non-negativity on base constants only, since P drops the other classes. An owner-reviewed default.
- **Unused URDB periods.** Some records define periods no schedule cell uses. The importer keeps them in place
  (no rules) so P rebuilds the same canonical program; V1 does not flag a component period without rules (it is
  never in force), only cells with no period or with two.
- **Flat demand in some months only.** URDB maps every month to a flat-demand period; the IR lets a season have no
  flat charge, and P maps such months to an added zero-rate period. Bill-neutral; listed because the IR and URDB
  shapes differ.
- **V5's "total average price".** EIA-861 bundled rows (revenue / sales) summed over every state the utility
  reports, because URDB records carry no state (an owner-reviewed default). A delivery-only tariff compared
  with a bundled price is what the [0.1, 3.0] band is meant to absorb.
