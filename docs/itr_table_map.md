# India TB Report household-contact tables (TPT plan Task 2)

Located 2 Dec 2026 by heading text in the pinned PDFs (`data/raw_manifest.csv`). PDF page numbers are 1-based
positions in the file, not printed page numbers. Each report gives the previous calendar year (edition 2022 → 2021).

| Edition (data year) | Index table (7.1) | Contacts <5 y (7.2) | Contacts ≥5 y (7.3) | All contacts (7.4) |
| --- | --- | --- | --- | --- |
| 2022 (2021) | p. 132 | p. 133 | p. 134 | p. 135 |
| 2023 (2022) | pp. 301–302 | pp. 303–304 | pp. 305–306 | pp. 307–308 |
| 2024 (2023) | pp. 280–281 | pp. 282–283 | pp. 284–287 | pp. 288–290 |

Edition 2022: table 7.3 covers ≥5-year contacts for July–December 2021 only, so 7.4 for 2021 mixes a full year of
<5 contacts with half a year of ≥5 contacts (verbatim title of 7.4: "TB Preventive Treatment (TPT) among eligible HHC
children <5year [2021] plus eligible HHC>/=5year [Jul to Dec 2021]").

## Column order (values after the State name)

**Index table, editions 2022 and 2024 (`IDX_A`):** notified_pbct; visited (printed % of notified); hhc_u5; avg_u5;
hhc_5p; avg_5p; hhc_any; avg_any; zero_u5; zero_5p; zero_any (the three "zero" columns: index patients with no
contact of that age, printed % of visited). Edition 2024 prints a share of hhc_any after hhc_u5 and hhc_5p.

**Index table, edition 2023 (`IDX_B`):** notified_pbct; visited; hhc_any; avg_any; hhc_u5 (printed % of hhc_any);
avg_u5; hhc_5p (printed % of hhc_any); avg_5p; zero_u5; zero_5p; zero_any.

**Contacts <5 years (`U5`, all editions):** hhc; screened (% of hhc); symptomatic (% of screened); evaluated;
diagnosed; treated; eligible ("not diagnosed TB and eligible for TPT"); initiated (% of eligible).

**Contacts ≥5 years (`P5`, all editions):** hhc; screened; symptomatic; evaluated; diagnosed; treated; not_dx
("TB not diagnosed (B−F)"); tbi_tested; tbi_positive; eligible ("TBI positives + testing not done among TB not
diagnosed"); initiated (% of eligible).

**All contacts (`ALL`, all editions):** hhc; screened; symptomatic; evaluated; diagnosed; treated; tbi_tested;
tbi_positive; eligible (footnote 2024: "total eligible for TPT = children <5 years HHC not diagnosed TB plus HHC >5
years positives for IGRA or TBI testing not done"); initiated (% of eligible).

Printed percentages are recomputed from counts only where their denominator is stated above (screened/hhc,
initiated/eligible, visited/notified_pbct); for the other columns the printed denominator is not consistent and the
percentage is stored but not checked. Known printed oddities: Manipur 2023 all contacts "13 (200%)" treated; several
"NA" cells in small States.
