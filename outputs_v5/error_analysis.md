# Error analysis (fine-tuned model; judge = gemini-3.5-flash-lite, 1-5)

## test_seen (n = 221)

| kind | n | ROUGE-L base | ROUGE-L ft | judge base | judge ft | ft judged >=4 |
|---|---|---|---|---|---|---|
| diagram | 65 | 0.165 | 0.439 | 1.91 | 2.91 | 23 |
| photo | 52 | 0.147 | 0.354 | 1.81 | 2.21 | 6 |
| table | 18 | 0.210 | 0.571 | 1.61 | 2.00 | 1 |
| text | 86 | 0.135 | 0.264 | 2.21 | 2.95 | 30 |

| outcome | answers |
|---|---|
| wrong (1-2): other invented or off-topic content | 83 |
| correct (4-5) | 60 |
| wrong (1-2): number not in the reference | 53 |
| partly correct (3) | 25 |

Examples judged 1:

- Q: In the OGMP guidance, what does a field emissions survey collect?
  - reference: Needed operational data onsite, using specialized equipment to identify methane emission sources and measure emission levels of unmitigated sources. These unmit
  - fine-tuned: A field emissions survey collects information that will be used to determine whether a mitigation option is cost-effective, e.g. scale and location of remaining
- Q: What is the role of an Organic Vapor Analyser (OVA) in methane leak detection, and what concentration range does it measure?
  - reference: An Organic Vapor Analyser (OVA) is a portable hydrocarbon detector that utilizes a flame ionization detector (FID). It can measure organic vapor concentrations 
  - fine-tuned: An OVA is a portable instrument that measures organic vapor levels in air. It operates within a temperature range of 0 to 50 °C (32 to 122 °F) and a humidity ra
- Q: For the OGMP, what is the default emission rate associated with a low-bleed pneumatic controller?
  - reference: If using default values, the emission rate from a low-bleed controller is 1.39 scfh or 0.04 scmh. When partners use default values for high-bleed controllers, t
  - fine-tuned: If not specified otherwise, the default emission rate that the OGMP uses for a low-bleed pneumatic controller is 37.3 scfh or 1.1 scmh. This baseline emission r
- Q: According to OGMP Table 1.3 (Default Emission Factors for Pneumatic Pumps), what is the methane emission factor for Oil & Gas Production – Pneumatic pumps - Piston ("Unmitigated")?
  - reference: According to OGMP Table 1.3 (Default Emission Factors for Pneumatic Pumps), the methane emission factor for Oil & Gas Production – Pneumatic pumps - Piston ("Un
  - fine-tuned: According to OGMP Table 1.3 (Default Emission Factors for Pneumatic Pumps), the methane emission factor for Oil & Gas Production – Pneumatic pumps - Piston ("Un

## test_unseen (n = 268)

| kind | n | ROUGE-L base | ROUGE-L ft | judge base | judge ft | ft judged >=4 |
|---|---|---|---|---|---|---|
| diagram | 46 | 0.165 | 0.388 | 2.04 | 2.43 | 7 |
| equation | 5 | 0.148 | 0.403 | 1.60 | 1.80 | 0 |
| photo | 24 | 0.157 | 0.387 | 1.96 | 2.46 | 4 |
| table | 39 | 0.178 | 0.405 | 2.18 | 3.23 | 18 |
| text | 154 | 0.137 | 0.193 | 2.21 | 2.36 | 21 |

| outcome | answers |
|---|---|
| wrong (1-2): other invented or off-topic content | 113 |
| wrong (1-2): number not in the reference | 69 |
| correct (4-5) | 50 |
| partly correct (3) | 36 |

Examples judged 1:

- Q: According to the OGMP guidance, what distance should be used for leak detection during annual fugitive component and equipment leak surveys with an infrared camera?
  - reference: Leak detection during annual surveys should be performed close enough to pinpoint the exact source of the leak to guide repairs, which is typically within 3 met
  - fine-tuned: For annual fugitive component and equipment leak surveys, the Partner can use an infrared camera to detect leaks by visual inspection if no other method is sele
- Q: In the OGMP guidance, what is the minimum distance required for the suction probe of an OVA or TVA from a seal or opening during screening?
  - reference: During leak screening, the suction probe of an OVA or TVA must be placed in close proximity, no more than one centimetre, of a seal or an opening where methane 
  - fine-tuned: No closer than 1 meter (4 feet). For optical leak imaging, where operators aim a beam of light at a sealed component from distances up to up to 30 meters (100 f
- Q: According to the OGMP guidance, what is the closest the suction probe of an OVA or TVA can be to a seal or opening during screening?
  - reference: During leak screening, the suction probe of an OVA or TVA must be placed in close proximity, no more than one centimetre, of a seal or an opening where methane 
  - fine-tuned: No closer than 14 centimeters (5 inches) from the seal or opening is prohibited. Excessive proximity could cause electrical arcing between the probe and the com
- Q: For which equipment in Table 2.5 is the default zero emission rate in scf/hr/source specified?
  - reference: The default zero emission rate in scf/hr/source for connectors in Table 2.5 is 2.94E-04, with a corresponding default zero emission rate of 8.33E-06 scm/hr/sour
  - fine-tuned: The default zero emission rate in scf/hr/source in Table 2.5 is 3.06E-04, with a corresponding default zero emission rate of 8.67E-06 scm/hr/source. For all ser
