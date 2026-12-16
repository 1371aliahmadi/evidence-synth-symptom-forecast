## Appendices

- **A2. Every synthetic setting and its source:** below (generated).
- **A3. Experiment log:** `docs/EXPERIMENT_LOG.md`.
- **C. Evidence quotes:** below (verbatim, with page or section and DOI).

### Glossary

| Term | Meaning |
|---|---|
| AUROC | Chance that a random hard day gets a higher score than a random normal day (0.5 = chance, 1 = perfect) |
| Per-person AUROC | AUROC within each person, then the median across people |
| "Like today" | Baseline: tomorrow will be as hard as today (or as her past hard-day rate) |
| Leave one dataset out | Train on 5 real datasets, test on the 6th; nested = also choose the model without the 6th |
| Bench people | Synthetic people kept apart and scored once at the end |
| Hard day | Her worst 20% of the previous 28 rated days and above her median |
| SYNTHETIC | Generated people, not real; settings from papers and real aggregates |
| Permutation importance | Accuracy lost when one input group is shuffled |
| FHIR | Health-data exchange standard (HL7) |
