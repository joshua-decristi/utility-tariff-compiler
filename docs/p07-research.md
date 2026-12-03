# Research notes: ComStock licence and the EIA-861 fields for V5

Read 2026-12-01, for the plausibility check (V5) and the panel licences. Every claim below has a source URL and a quote. Quotes from web pages were
extracted with a page-fetch tool and should be spot-checked by hand before they are cited elsewhere; quotes from
the EIA-861 file are its header cells, read from the file itself.

## 1. ComStock licence: **not confirmed** (two official sources name different licences)

The commercial sector panel is built from ComStock 2024 AMY2018 release 2 climate-zone aggregates on
the OEDI data lake (`src/tariff_compiler/engine/panels.py`, `COM`). The derived profiles stay in the git-ignored
`data/work/panels/`; only their hashes are committed (`bench-v0/panels_manifest.json`).

| #   | Claim                                                                                                  | Source                                                           | Quote                                                                                                                                                                                                                  |
| --- | ------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | The AWS Open Data registry entry for the bucket the panels come from names a ComStock-specific licence | https://registry.opendata.aws/nrel-pds-building-stock/           | License: "ComStock License and ResStock License"; dataset "End-Use Load Profiles for the U.S. Building Stock"; "These EULPs were created by calibrating the ResStock and ComStock physics-based building stock models" |
| 2   | That "ComStock License" link points to the ComStock source-code licence                                | same page (link target)                                          | https://github.com/NatLabRockies/ComStock/blob/main/LICENSE.txt                                                                                                                                                        |
| 3   | The linked file is a BSD-style software licence; it does not mention data                              | https://raw.githubusercontent.com/NREL/ComStock/main/LICENSE.txt | "ComStock™, Copyright (c) 2025 Alliance for Sustainable Energy, LLC. All rights reserved." / "Redistribution and use in source and binary forms, with or without modification, are permitted provided that the"        |
| 4   | DOE CODE records the ComStock code as BSD-3                                                            | https://www.osti.gov/doecode/biblio/62900                        | (search-result summary, not a page quote: "BSD 3-clause \"New\" or \"Revised\" License")                                                                                                                               |
| 5   | The OEDI submission for the same dataset family is under CC BY 4.0                                     | https://data.openei.org/submissions/4520                         | "Content is available under Creative Commons Attribution 4.0 unless otherwise noted." (site-wide footer; the submission's licence link is CC BY 4.0)                                                                   |
| 6   | Suggested citation for the dataset                                                                     | https://data.openei.org/submissions/4520                         | "Wilson, Eric, et al. _End-Use Load Profiles for the U.S. Building Stock_. National Renewable Energy Laboratory (NREL)," "14 October, 2021, Open Energy Data Initiative (OEDI). https://doi.org/10.25984/1876417."     |

**Status: not confirmed.** The registry points the ComStock data to a software licence (BSD-style, attribution
and disclaimer conditions), while OEDI states CC BY 4.0, and submission 4520 is the 2021 release, not the 2024
release 2 the panels use. Neither source restricts use for research; both require attribution or notice. No
source was found that states terms for the 2024 release 2 aggregates specifically (the ComStock documentation
site, comstock.nrel.gov, did not resolve on 2026-12-01; its GitHub-pages citation page returned 404).

What follows for the project, until the owner confirms: cite the dataset as in row 6 and keep the BSD notice
with any redistributed derivative; do not redistribute the derived panel profiles (the repo already does not).
ResStock (residential panel) is listed beside ComStock in row 1; `panels.py` records it as CC-BY-4.0 from the
same OEDI source, with the same caveat.

## 2. EIA-861 fields for V5: **confirmed** from the 2025 file

V5: bill/kWh on one sector-typical panel load vs the utility's EIA-861 **total** average price for the
sector; flag outside [0.1, 3.0].

| #   | Claim                                                                              | Source                                                       | Quote                                                                                                                                                                                |
| --- | ---------------------------------------------------------------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 1   | The "Sales to Ultimate Customers" data hold revenue, sales and customers by sector | https://www.eia.gov/electricity/data/eia861/                 | "The data contain revenue, sales (in megawatthours), and customer count of electricity delivered to end-use customers" "by state, sector, and balancing authority"                   |
| 2   | Latest release                                                                     | same page                                                    | "Release date: October 7, 2026 (final data)"; "2025 final data"                                                                                                                      |
| 3   | Small utilities file a short form                                                  | same page                                                    | "The short form is intended for smaller bundled-service utilities and has less detailed responses."                                                                                  |
| 4   | File and sheet                                                                     | https://www.eia.gov/electricity/data/eia861/zip/f8612025.zip | file `Sales_Ult_Cust_2025.xlsx`, sheets "States", "Territories", "Decoupled"                                                                                                         |
| 5   | Utility key and row qualifiers (sheet "States", header row 3)                      | same file                                                    | "Data Year", "Utility Number", "Utility Name", "Part", "Service Type", "Data Type\nO = Observed\nI = Imputed", "State", "Ownership", "BA Code"                                       |
| 6   | Sector blocks and units (header rows 1-3)                                          | same file                                                    | row 1: "RESIDENTIAL", "COMMERCIAL", "INDUSTRIAL", "TRANSPORTATION", "TOTAL"; row 2 under each: "Revenues", "Sales", "Customers"; row 3: "Thousand Dollars", "Megawatthours", "Count" |
| 7   | EIA data may be reused with an acknowledgment                                      | https://www.eia.gov/about/copyrights_reuse.php               | "U.S. government publications are in the public domain and are not subject to copyright protection." "you should use an acknowledgment, which includes the publication date"         |

Aggregate counts over the "States" sheet (2,869 data rows): Service Type Bundled 1,955 / Energy 840 / Delivery 74;
Part A 1,864 / B 840 / D 91 / C 74; Data Type observed 2,687 / imputed 182.

**Fields V5 needs:** `Utility Number` (joins URDB `eiaid`), `State`, `Service Type`, `Data Type`, and for the
record's sector (URDB `Residential` / `Commercial`) the `Revenues` (thousand dollars) and `Sales` (megawatthours)
columns. Average price in $/kWh = Revenues / Sales, because thousand dollars per MWh is dollars per kWh.

Open for the IR and verifier work (an interpretation, to be listed for the owner, not decided here): a utility can have Bundled,
Energy-only and Delivery-only rows (Parts A-D), possibly in several states. "Total average price" most directly
means the Bundled (Part A) rows; utilities with no Bundled row in the record's state would make V5 abstain. Imputed
rows (Data Type I) are usable but should be counted.
