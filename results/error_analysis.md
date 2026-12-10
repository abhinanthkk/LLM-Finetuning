# Automated error analysis — OGMP QA

This report uses reference-based automatic metrics only. It does not assign a correctness label. Low text overlap, low semantic similarity, or a missed reference number is a signal for manual review, not proof that an answer is wrong.

## Split-level overview

| Split | Rows | Base questions | Mean sentence BLEU | ROUGE-L | Relevance | Number recall (numeric references) |
|---|---:|---:|---:|---:|---:|---:|
| seen | 220 | 52 | 20.732 | 0.356 | 0.868 | 0.431 (64 rows) |
| unseen | 272 | 67 | 12.472 | 0.276 | 0.858 | 0.276 (68 rows) |
| new | 139 | 31 | 6.344 | 0.211 | 0.833 | 0.013 (15 rows) |

## Results by QA kind

The table compares the base output with the fine-tuned output. Kind labels are text, table, diagram, photo, and equation.

| Split | Kind | Rows | Base ROUGE-L | Fine-tuned ROUGE-L | Base relevance | Fine-tuned relevance | Fine-tuned number recall* |
|---|---|---:|---:|---:|---:|---:|---:|
| seen | diagram | 65 | 0.173 | 0.428 | 0.835 | 0.905 | 0.783 |
| seen | photo | 52 | 0.155 | 0.359 | 0.761 | 0.837 | — |
| seen | table | 17 | 0.201 | 0.449 | 0.869 | 0.940 | 0.283 |
| seen | text | 86 | 0.137 | 0.282 | 0.805 | 0.845 | 0.266 |
| unseen | diagram | 46 | 0.168 | 0.330 | 0.813 | 0.849 | 0.500 |
| unseen | equation | 5 | 0.156 | 0.363 | 0.910 | 0.933 | — |
| unseen | photo | 24 | 0.159 | 0.359 | 0.791 | 0.869 | — |
| unseen | table | 43 | 0.191 | 0.439 | 0.854 | 0.915 | 0.556 |
| unseen | text | 154 | 0.137 | 0.198 | 0.830 | 0.841 | 0.084 |
| new | text | 139 | 0.131 | 0.211 | 0.823 | 0.833 | 0.013 |

*Number recall is calculated only for rows whose canonical short answer contains at least one number. It checks whether those reference numbers appear in the fine-tuned answer; units and technical meaning are not validated.

## Metric changes by split

| Split | Metric | Base | Fine-tuned | Change (fine-tuned − base) |
|---|---|---:|---:|---:|
| seen | Mean sentence BLEU | 3.492 | 20.732 | +17.241 |
| seen | ROUGE-L | 0.157 | 0.356 | +0.199 |
| seen | Relevance | 0.808 | 0.868 | +0.060 |
| unseen | Mean sentence BLEU | 3.302 | 12.472 | +9.170 |
| unseen | ROUGE-L | 0.153 | 0.276 | +0.122 |
| unseen | Relevance | 0.829 | 0.858 | +0.029 |
| new | Mean sentence BLEU | 1.846 | 6.344 | +4.498 |
| new | ROUGE-L | 0.131 | 0.211 | +0.081 |
| new | Relevance | 0.823 | 0.833 | +0.010 |

## Examples for manual review

These are the three lowest-ROUGE-L fine-tuned answers in each split. Low overlap can also occur for a valid paraphrase; compare the full source and answer before classifying a failure.

### seen

- **Question:** What determines how much a reciprocating compressor rod packing system leaks?
  - **ROUGE-L / relevance / number recall:** 0.129 / 0.818 / —
  - **Reference:** Cylinder pressure, the fitting and alignment of the packing parts, and the wear on the rings and rod shaft. While all packing systems leak under normal conditions based on these factors, leak rates increase over time as the system ages and experiences wear on the packing rings and piston rod. Additionally, factors other than normal wear such as fau
  - **Fine-tuned answer:** A factor of 150% is used for typical leak rates when calculating leaker emission factors for rod packing systems. Partners can use this default leakage factor of 150% if they do not select direct measurement or require a quick, approximate leak rate for estimation purposes. The calculation also allows for an average number of cylinders per compress
- **Question:** What safety issue arises when measuring glycol dehydrator regenerator vents?
  - **ROUGE-L / relevance / number recall:** 0.131 / 0.776 / 0.000
  - **Reference:** Even with a vent air condenser the vent can be well above 140°F (60°C), the temperature above which personnel protection is required, so Partners must confirm their tools can measure safely at those conditions. Prior to measurement, Partners should determine where the regenerator gas stream is routed and view the system overall with an IR leak imag
  - **Fine-tuned answer:** Measuring regenerator vent temperatures and pollutant concentrations requires extra care because hot fumes can cause severe burns or toxicant inhalation. Partners should ensure that all vents are completely captured or routed to a nearby open vent stack whenever possible, with instruments installed according to the manufacturer's instructions to ac
- **Question:** For the OGMP guidance, what are the four flow regimes in a gas well?
  - **ROUGE-L / relevance / number recall:** 0.134 / 0.697 / —
  - **Reference:** Four main flow regimes normally occur in a gas well during its lifecycle, categorized as mist flow, annular flow, slug flow, and bubble flow in order of decreasing gas velocity. Initial flow is usually mist flow with sufficient gas velocity to carry liquids as droplets, while slower regimes include annular flow, slug flow with liquids separated by 
  - **Fine-tuned answer:** Darcy's law applies across the three porous regimes of tubing small enough to reflect no significant backpressure, where fluid movement is constrained by liquid burden and gas velocity equals or exceeds the critical gas velocity for clearing the tubing, casing volume and pressure are balanced via gas venting or injection, and gas velocity becomes z

### unseen

- **Question:** Could you explain what must be installed to retrofit high-bleed pneumatic controllers to low-bleed, and when is it done?
  - **ROUGE-L / relevance / number recall:** 0.102 / 0.796 / —
  - **Reference:** The work is done during shutdown of the related equipment or system and requires low-bleed or intermittent-bleed controllers or retrofit kits, plus any additional piping and fittings needed. When implementing this technology during equipment shutdown to reduce emissions from pneumatic devices, partners must install an instrument air compressor, a p
  - **Fine-tuned answer:** To reduce emissions, operators only need to install low-bleed controllers if they already have a reliable source of compressed air or utility gas onsite. These controllers operate in continuous bleed mode, where the actuation gas vent stream continuously flows to the atmosphere. The process involves installing a native gas pressureless pneumatic co
- **Question:** How much gas may a new, properly fitted packing system on a small to medium size production compressor lose?
  - **ROUGE-L / relevance / number recall:** 0.105 / 0.720 / 0.000
  - **Reference:** Approximately 11 to 12 standard cubic feet per hour (scfh). As the system ages, however, leak rates will increase from wear on the packing rings and piston rod. All packing systems leak under normal conditions, the amount of which depends on cylinder pressure, fitting and alignment of the packing parts, and amount of wear on the rings and rod shaft
  - **Fine-tuned answer:** About 2.26 scmh (78 scfh), from routine operation. Partners can achieve cost-efficient methane emission reductions by replacing high-bleed pneumatic devices with low-bleed ones, which require monthly annual maintenance consisting of checking and adjusting the bleed rate. Partners should consider converting high-bleed controllers in parallel with si
- **Question:** In the OGMP guidance, what is the schedule for overhaul of screw-type instrument air compressors and what is the cost?
  - **ROUGE-L / relevance / number recall:** 0.115 / 0.741 / 0.000
  - **Reference:** Every five to six years, usually by exchanging the compressor core for a rebuilt one at about $4,000, plus $700 in labor, with a $650 salvage value. For screw-type instrument air compressors, partners should expect this overhaul schedule to maintain reliability when operating instrument air systems, which also involve installation and energy costs 
  - **Fine-tuned answer:** Overhaul is typically performed on a cyclical basis at intervals that depend on the age and operating hours of the compressor, with costs varying among different equipment and component replacement strategies. Smaller compressors may be replaced by larger ones when capacity increases, while older equipment may be replaced by newer systems depending

### new

- **Question:** What are the effects of coolant injection in a wet screw VRU compressor, according to the OGMP guidance?
  - **ROUGE-L / relevance / number recall:** 0.105 / 0.757 / —
  - **Reference:** It lowers gas discharge temperature and improves compressor efficiency, but the volume added by the coolant decreases the effective volume for gas. Wet screw compressors are frequently chosen for vapor recovery unit applications to achieve high single-stage compression ratios due to this coolant injection, requiring Partners to model compressor per
  - **Fine-tuned answer:** Coolant injection reduces the overall湿度of the compressed air, which increases its density and decreases its volumetric capacity. The amount of injected coolant depends on the temperature of the seal oil and the pressure of the seal oil discharge. A common ratio for the wet seal circulation oil flow rate to the dry seal is 1:4, meaning that for ever
- **Question:** In the OGMP guidance, when may a Partner use an alternative quantification methodology for liquids unloading?
  - **ROUGE-L / relevance / number recall:** 0.111 / 0.663 / —
  - **Reference:** When direct measurement is not selected, feasible or practical; there are separate calculations for wells with and without plunger lifts. For manual, intermittent, or plunger lift wells where flow is routed to an atmospheric production tank during liquids unloading, an engineering calculation approach can be utilized if direct measurement is not ch
  - **Fine-tuned answer:** A Partner may use an alternative quantification methodology for liquids unloading if it is judged to be similar or more accurate by the Partner. When an alternative method is used, it shall be documented and explained in the Annual Report. The CCAC OGMP recommends consistent quantification methodologies to ensure comparable evaluation of mitigation
- **Question:** What are the effects of coolant injection in a wet screw VRU compressor?
  - **ROUGE-L / relevance / number recall:** 0.114 / 0.875 / —
  - **Reference:** It lowers gas discharge temperature and improves compressor efficiency, but the volume added by the coolant decreases the effective volume for gas. Wet screw compressors are frequently chosen for vapor recovery unit applications to achieve high single-stage compression ratios due to this coolant injection, requiring Partners to model compressor per
  - **Fine-tuned answer:** Coolant injection is used to combat cavitation, which occurs when vapor condenses on the walls of the compressor, creating bubbles that collapse inside the tube. To prevent this, the screw compressor must have a good seal, either with packing cups or with dry seals. Wet screw compressors typically include both types of seals in their design. Becaus
