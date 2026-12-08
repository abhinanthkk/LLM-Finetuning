# Automated error analysis — v7 OGMP QA

This report uses reference-based automatic metrics only. It does not assign a correctness label. Low text overlap, low semantic similarity, or a missed reference number is a signal for manual review, not proof that an answer is wrong.

## Split-level overview

| Split | Rows | Base questions | Mean sentence BLEU | ROUGE-L | Relevance | Number recall (numeric references) |
|---|---:|---:|---:|---:|---:|---:|
| seen | 221 | 52 | 19.546 | 0.350 | 0.865 | 0.318 (65 rows) |
| unseen | 268 | 67 | 12.480 | 0.279 | 0.854 | 0.287 (64 rows) |
| new | 139 | 31 | 6.474 | 0.207 | 0.821 | 0.127 (15 rows) |

## Results by QA kind

The table compares the base output with the v7 output. Kind labels are text, table, diagram, photo, and equation.

| Split | Kind | Rows | Base ROUGE-L | v7 ROUGE-L | Base relevance | v7 relevance | v7 number recall* |
|---|---|---:|---:|---:|---:|---:|---:|
| seen | diagram | 65 | 0.173 | 0.424 | 0.834 | 0.902 | 0.600 |
| seen | photo | 52 | 0.158 | 0.372 | 0.759 | 0.831 | — |
| seen | table | 18 | 0.208 | 0.449 | 0.872 | 0.933 | 0.513 |
| seen | text | 86 | 0.138 | 0.260 | 0.806 | 0.843 | 0.062 |
| unseen | diagram | 46 | 0.167 | 0.327 | 0.818 | 0.860 | 0.545 |
| unseen | equation | 5 | 0.143 | 0.340 | 0.887 | 0.927 | — |
| unseen | photo | 24 | 0.162 | 0.316 | 0.788 | 0.833 | — |
| unseen | table | 39 | 0.183 | 0.463 | 0.845 | 0.911 | 0.601 |
| unseen | text | 154 | 0.137 | 0.210 | 0.830 | 0.838 | 0.102 |
| new | text | 139 | 0.131 | 0.207 | 0.823 | 0.821 | 0.127 |

*Number recall is calculated only for rows whose canonical short answer contains at least one number. It checks whether those reference numbers appear in the fine-tuned answer; units and technical meaning are not validated.

## Metric changes by split

| Split | Metric | Base | v7 | Change (v7 − base) |
|---|---|---:|---:|---:|
| seen | Mean sentence BLEU | 3.645 | 19.546 | +15.900 |
| seen | ROUGE-L | 0.159 | 0.350 | +0.191 |
| seen | Relevance | 0.808 | 0.865 | +0.057 |
| unseen | Mean sentence BLEU | 3.246 | 12.480 | +9.234 |
| unseen | ROUGE-L | 0.151 | 0.279 | +0.127 |
| unseen | Relevance | 0.827 | 0.854 | +0.026 |
| new | Mean sentence BLEU | 1.846 | 6.474 | +4.628 |
| new | ROUGE-L | 0.131 | 0.207 | +0.077 |
| new | Relevance | 0.823 | 0.821 | -0.002 |

## Examples for manual review

These are the three lowest-ROUGE-L v7 answers in each split. Low overlap can also occur for a valid paraphrase; compare the full source and answer before classifying a failure.

### seen

- **Question:** What safety risk is associated with measuring glycol dehydrator regenerator vents?
  - **ROUGE-L / relevance / number recall:** 0.099 / 0.646 / 0.000
  - **Reference:** Even with a vent air condenser the vent can be well above 140°F (60°C), the temperature above which personnel protection is required, so Partners must confirm their tools can measure safely at those conditions. Prior to measurement, Partners should determine where the regenerator gas stream is routed and view the system overall with an IR leak imag
  - **v7 answer:** Measurement variability and the potential for an explosion or fire when a vent is not closed cause safety risks that should be minimized. To ensure consistent quantification of emissions and proper tracking of mitigation equipment status, measurement variability and safety risks must be addressed during routine maintenance checks. Regular inspectio
- **Question:** In the OGMP guidance, where is the turbine meter with totalizer fitted?
  - **ROUGE-L / relevance / number recall:** 0.112 / 0.664 / —
  - **Reference:** In the fugitives guidance photo, the turbine meter with totalizer is fitted to a vent pipe on the roof of a tank, next to a flanged opening. The accompanying figure description further clarifies that the turbine meter features a round body with a small turbine inside along with a display housing having a red ring on top, illustrating how the measur
  - **v7 answer:** To within 1 percent of the total flow rate. Total gas flow rates exceeding 200 million standard cubic feet per year (Mscf per year) per turbine meter need to be recorded as average flow rates for the year. These devices are available in a variety of sizes from 10 to 30 centimeters (4 to 12 inches) and operate across a temperature range of -18 to 10
- **Question:** Which factors should be used to quantify a leak that can be seen with a gas imaging camera?
  - **ROUGE-L / relevance / number recall:** 0.132 / 0.759 / —
  - **Reference:** The leak factors should be used to quantify a leak that can be seen with a gas imaging camera. These leak emission factors are provided in Table 2.7 as alternative values for optical gas imaging technologies across various component types and specified leak definitions measured in grams per hour based on U.S. EPA guidelines.
  - **v7 answer:** The camera operator's personal experience and training, together with the facility's overall operating and maintenance history in using these devices, determine how often leaks visible on screen are recorded. Leaks that become visible on screen are typically recorded every day during baseline screening or annually thereafter for medium and larger c

### unseen

- **Question:** For a new, properly fitted rod packing system, what is the typical methane emission rate at small to medium production compressor levels?
  - **ROUGE-L / relevance / number recall:** 0.086 / 0.746 / 0.000
  - **Reference:** Approximately 11 to 12 scfh (0.5 scm/h). All packing systems leak under normal conditions, with amounts depending on cylinder pressure, fitting and alignment of the packing parts, and the amount of wear on the rings and rod shaft. As the system ages over thousands of hours of operation, wear increases leak rates, while lubricating oil injected into
  - **v7 answer:** At small to medium production compressor levels, approximately 1.3 average natural gas per inch of shaft diameter, or 49.1 average standard cubic feet per piston rod foot, is considered typical for a new, properly fitted rod packing system. This typical methane emission rate varies slightly among compressor types and operating conditions but provid
- **Question:** For what equipment and emissions are acoustic leak detection methods applied in gas piping systems?
  - **ROUGE-L / relevance / number recall:** 0.097 / 0.823 / —
  - **Reference:** Acoustic leak detection utilizes portable screening devices to detect the sound signal generated when pressurized gas escapes past an improperly sealed valve plug or gate. Operators place a handheld sensor directly on the equipment to record sound intensity readings, which provide a relative estimate of leak magnitude. For example, a leak with a hi
  - **v7 answer:** Acoustic leak detectors can cost between $1,000 and $20,000, depending on instrument sensitivity, size and any associated equipment/parts. These detectors can identify either high or low frequency signals and are useful for detecting methane leaks from all components in any environment. They require no power source other than an external ac signal,
- **Question:** In the OGMP guidance, what low-cost measure can reduce glycol dehydrator emissions?
  - **ROUGE-L / relevance / number recall:** 0.100 / 0.779 / —
  - **Reference:** Optimizing or reducing the glycol circulation rate and the stripping gas flow rate. Many dehydrators circulate more glycol than needed, which barely improves moisture quality but increases emissions. Partners should consider optimizing and reducing both the glycol circulation rate and the stripping gas injection flow rate to reduce emissions at a n
  - **v7 answer:** A venting bag or finger filter can be a cheap and effective solution to capture gas vented from glycol dehydrator vents. These simple equipment interventions are recommended mitigation measures that cost approximately $200 each, alongside other tools such as a vane anemometer costing $1,000 to measure flow rates and an infrared leak detector for id

### new

- **Question:** For which equipment is methane venting common?
  - **ROUGE-L / relevance / number recall:** 0.084 / 0.787 / —
  - **Reference:** Locally, with no other equipment associated with its emissions. A chemical injection pump typically vents methane locally during its operation. When quantifying annual volumetric methane emissions from uncontrolled pneumatic devices and pumps, direct measurement should start with an engineering analysis to accurately identify measurement points and
  - **v7 answer:** Methane venting is most commonly associated with compressor and storage tank operations, where dissolved light hydrocarbons escape from liquid stored in the tank or released from compressed natural gas. Other operations that can emit significant volumes of methane include glycol dehydrators in which methane is entrained by the regenerator dump valv
- **Question:** According to the OGMP guidance, what is the relationship between LDAR and DI&M in terms of repair requirements?
  - **ROUGE-L / relevance / number recall:** 0.106 / 0.753 / —
  - **Reference:** DI&M is based on cost-effective methane emission reduction, whereas LDAR defines leaks that must be repaired even when not economical. While both programs share the objective of reducing fugitive emissions, LDAR regulations implemented for regulatory compliance in some countries are very prescriptive and inflexible, involving considerable record-ke
  - **v7 answer:** LDAR inspection and maintenance programs are essentially extensions of existing directed inspection and maintenance programs for equipment used in methane-containing gas environments. Partners may find that implementing LDAR requires minimal additional training or resources beyond these baseline directed inspection and maintenance protocols. Howeve
- **Question:** According to the OGMP guidance, which pneumatic devices are not subject to the pneumatics core source?
  - **ROUGE-L / relevance / number recall:** 0.111 / 0.711 / —
  - **Reference:** Manual shut-off pneumatic valves and gas pressure regulators. Actuation gas regulation is done in several ways, including manual open and close shut-off valves and automatically by measurement of process parameters. While automatic controllers feature continuous or intermittent bleed streams that vent to the atmosphere, gas pressure regulators disc
  - **v7 answer:** Pneumatic devices driven by solar, electric or mechanical energy are not part of the core source category. According to Table 1.1 configurations, pneumatic devices utilize gas pressure to alternately push on one side and pull on another side of a diaphragm in a piston pump, with possible exceptions listed in Annex A. These alternative pneumatic pum
