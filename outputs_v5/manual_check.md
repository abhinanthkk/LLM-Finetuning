# Manual check: 30 fine-tuned answers (15 seen, 15 unseen), read against the reference (graded by Claude, one row per distinct question, random seed 7)

C = correct, P = partly correct, W = wrong.

| set | C | P | W |
|---|---|---|---|
| seen (15) | 3 (s11, s13, s14) | 5 (s1, s2, s4, s7, s10) | 7 (s0, s3, s5, s6, s8, s9, s12) |
| unseen (15) | 3 (u3, u6, u13) | 3 (u4, u5, u8) | 9 (u0, u1, u2, u7, u9, u10, u11, u12, u14) |
| total (30) | 6 (20%) | 8 (27%) | 16 (53%) |

Typical failures: a wrong number in a correct sentence form (table rows s8, s9, s12, u7, u14), invented content (s0, u1, u2, u9),
wrong description of a photo or diagram (s3, u11, u12). u6 (scan distance 15 m) is partly a leak: that fact is
entangled with a training pair in the same figure description. The judge (gemini-3.5-flash-lite) rated 27% of seen and 19% of
unseen answers 4-5, close to this reading.
