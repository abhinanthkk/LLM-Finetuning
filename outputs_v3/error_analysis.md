# Error analysis (fine-tuned model; judge = gemini-3.5-flash-lite, 1-5)

## test_seen (n = 221)

| kind | n | ROUGE-L base | ROUGE-L ft | judge base | judge ft | ft judged >=4 |
|---|---|---|---|---|---|---|
| diagram | 65 | 0.030 | 0.399 | 2.17 | 2.92 | 24 |
| photo | 52 | 0.055 | 0.200 | 2.17 | 1.94 | 4 |
| table | 18 | 0.162 | 0.697 | 1.44 | 2.33 | 6 |
| text | 86 | 0.062 | 0.274 | 2.53 | 2.72 | 29 |

| outcome | answers |
|---|---|
| wrong (1-2): other invented or off-topic content | 102 |
| correct (4-5) | 63 |
| wrong (1-2): number not in the reference | 34 |
| partly correct (3) | 22 |

Examples judged 1:

- Q: What can measurement contribute when a sound basis is in place, according to OGMP Appendix A?
  - reference: Greater certainty on emissions levels and economic costs and benefits (value of gas saved).
  - fine-tuned: It counts as evidence that a mitigation option is in place and functioning properly.
- Q: Could you explain what measurement can contribute when a sound basis is in place, according to OGMP Appendix A?
  - reference: Greater certainty on emissions levels and economic costs and benefits (value of gas saved).
  - fine-tuned: Direct measurement with instruments, engineering calculation with software, or the estimated emission rate from the sound level measured with a handheld meter.
- Q: For OGMP Appendix A, what can measurement contribute when a sound basis is in place?
  - reference: Greater certainty on emissions levels and economic costs and benefits (value of gas saved).
  - fine-tuned: Measurements serve as a quick check to see whether a repair has been properly done, and they provide evidence that a repair is not occurring again.
- Q: What is the role of measurement when a sound basis is in place, according to OGMP Appendix A?
  - reference: Greater certainty on emissions levels and economic costs and benefits (value of gas saved).
  - fine-tuned: It is simply recording the measured values over time.

## test_unseen (n = 268)

| kind | n | ROUGE-L base | ROUGE-L ft | judge base | judge ft | ft judged >=4 |
|---|---|---|---|---|---|---|
| diagram | 46 | 0.037 | 0.277 | 2.04 | 2.76 | 13 |
| equation | 5 | 0.087 | 0.547 | 1.40 | 2.40 | 1 |
| photo | 24 | 0.050 | 0.307 | 2.12 | 2.29 | 5 |
| table | 39 | 0.084 | 0.395 | 2.10 | 2.90 | 15 |
| text | 154 | 0.071 | 0.165 | 2.31 | 2.45 | 28 |

| outcome | answers |
|---|---|
| wrong (1-2): other invented or off-topic content | 124 |
| correct (4-5) | 62 |
| wrong (1-2): number not in the reference | 54 |
| partly correct (3) | 28 |

Examples judged 1:

- Q: Could you explain which quantification equipment is listed in Appendix A for hydrocarbon liquid storage tanks according to the OGMP guidance?
  - reference: Turbine meter, calibrated vent bag, vane anemometer, hotwire anemometer and high volume sampler (the last four marked with an asterisk).
  - fine-tuned: TANKS: VERTEX, 3D MRI, 4S, FIDONET, GLORP, IODP and TANKSTARS; VACUUM: VACUUM TANK ANALYZER; SCANNING: SHARC, TomoScan and VoluMeNeXe.
- Q: During annual fugitive component and equipment leak surveys with an infrared camera, at what distance should leak detection be performed?
  - reference: Leak detection during annual surveys should be performed close enough to pinpoint the exact source of the leak to guide repairs, which is typically within 3 met
  - fine-tuned: For too large a survey area where the team needs to move between devices, leakers can be identified and repaired while the next survey begins.
- Q: Could you explain at what distance leak detection should be conducted during annual fugitive component and equipment leak surveys using an infrared camera?
  - reference: Leak detection during annual surveys should be performed close enough to pinpoint the exact source of the leak to guide repairs, which is typically within 3 met
  - fine-tuned: At least 10 meters (33 feet) from the leaking component, with the camera held against the body of the equipment being scanned.
- Q: For what distance should leak detection be carried out during annual fugitive component and equipment leak surveys using an infrared camera?
  - reference: Leak detection during annual surveys should be performed close enough to pinpoint the exact source of the leak to guide repairs, which is typically within 3 met
  - fine-tuned: From a distance of 30 meters (100 feet), view the entire component or equipment surface with the camera's sweep mode.
