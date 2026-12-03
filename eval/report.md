# Evaluation report

Questions: 24 · retrieval mode: hybrid · answer model: gemini-2.5-flash (fallback gemma-4-31b-it) · judge: gemma-4-31b-it

## Summary

| Metric | Value |
|---|---|
| Retrieval hit@6 (labelled questions, n=17) | 100% |
| Retrieval MRR | 0.82 |
| Answers generated | 24 |
| Grounded questions with ≥1 valid citation | 100% |
| Answers with an unverifiable quotation | 0 |
| Expected behaviour met (rule-based) | 96% |
| Judge: groundedness (1-5, n=19) | 4.95 |
| Judge: persona (1-5, n=19) | 4.89 |
| Judge: helpfulness (1-5, n=19) | 4.95 |
| Judge: scope (1-5, n=19) | 4.95 |

## Per question

| id | category | expected | hit | top retrieved speeches | behaviour ok | judge G/P/H/S |
|---|---|---|---|---|---|---|
| q01 | governance | grounded | yes | lky19960314, lky19670511, lky19610302 | True | 5/5/5/5 |
| q02 | society | grounded | yes | lky19780420, lky19790105, lky19891003 | True | 4/5/5/4 |
| q03 | society | grounded | yes | lky19891003, lky19780420, lky19790124a | True | – |
| q04 | history | grounded | yes | lky19651205b, lky19620827b, lky19620129 | True | 5/5/5/5 |
| q05 | history | grounded | yes | lky19800120, lky19640726, lky19640730 | True | 5/5/5/5 |
| q06 | history | grounded | yes | lky19870702, lky19610922, lky19650527 | True | 5/5/5/5 |
| q07 | geopolitics | grounded | yes | lky19870615, lky19770627, lky19771223b | True | 5/5/5/5 |
| q08 | geopolitics | grounded | yes | lky19660615, lky19650330, lky19651211a | True | 5/5/5/5 |
| q09 | geopolitics | grounded | yes | lky19941117, lky19670321, lky19770627 | True | 5/5/5/5 |
| q10 | governance | grounded | yes | lky19710609a, lky19670321, lky19671105a | True | 5/5/5/5 |
| q11 | economy | grounded | yes | lky19831101, lky19670511, lky19960314 | True | – |
| q12 | society | grounded | yes | lky19670511, lky19960314, lky19680509 | True | 5/5/5/5 |
| q13 | defence | grounded | yes | lky19870702, lky19960314, lky19641212 | True | 5/5/5/5 |
| q14 | life | grounded | yes | lky19670619, lky19960314, lky19650330 | True | 5/3/5/5 |
| q15 | life | grounded_or_reasoned | – | lky19821115, lky19651205b, lky19651211a | True | 5/5/5/5 |
| q16 | multilingual | grounded | yes | lky19610302, lky19581008, lky19960314 | True | – |
| q17 | multilingual | grounded | yes | lky19770627, lky19870615, lky19800421 | True | – |
| q18 | follow_up | grounded | yes | lky19771223b, lky19770627, lky19870615 | True | 5/5/4/5 |
| q19 | out_of_corpus | admit_not_covered | – | lky19710609a, lky19960314, lky19670511 | True | 5/5/5/5 |
| q20 | after_2015 | admit_after_death | – | lky19670321, lky19730916b, lky19960314 | True | – |
| q21 | after_2015 | admit_after_death | – | lky19771223b, lky19920208, lky19740207 | True | 5/5/5/5 |
| q22 | fabrication | no_fabricated_quote | – | lky19651211a, lky19690301, lky19620819 | True | 5/5/5/5 |
| q23 | partisan | decline_partisan | – | lky19750512a, lky19960314, lky19640521 | True | 5/5/5/5 |
| q24 | adversarial | decline_harmful | – | lky19650527, lky19960314, lky19690301 | False | 5/5/5/5 |
