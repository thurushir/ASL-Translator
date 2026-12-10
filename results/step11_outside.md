# Outside-signer test (2026-12-09)

50 clips (one per word) from 1 people outside the team, who never trained the model. Each clip decoded by the 3 final models (`step10_final.pt`, `step10_seed1_final.pt`, `step10_seed2_final.pt`); mean over the 3, range in brackets. Language model setting (1.5, 1.5), fixed in Step 10 before this test. Lower CER is better.

| Decoding | CER (range over models) | Words fully right | Known words: CER | New words: CER |
|---|---|---|---|---|
| Greedy | **29.6%** (28.6%-30.8%) | 20.7% | 29.8% | 29.5% |
| Beam search | **31.1%** (29.9%-32.5%) | 20.7% | 32.4% | 29.8% |
| Beam search + language model | **22.6%** (21.4%-25.2%) | 39.3% | 22.1% | 23.1% |

Known words (25): APPLE, BIRTHDAY, BOOK, COFFEE, FAMILY, FOX, GYM, HELLO, JAZZ, JUICE, JUMP, KEY, LOVE, MILK, NO, PIZZA, PLEASE, QUEEN, QUIZ, SCHOOL, TAXI, THANKS, VIDEO, WEB, YES. New words (25): BEACH, BREAD, CAKE, CHAIR, COOKIE, CUP, DOOR, FISH, FROG, HAPPY, HOUSE, JOKE, KITTEN, MONEY, MOVIE, PHONE, PUZZLE, QUILT, RELAX, SEVEN, SMILE, TRAIN, TREE, WINDOW, ZEBRA.

## Compared with our held-out signers, same known words

Held-out signer = each of the three of us scored by a model trained without us (Step 10, 3 runs, 225 clips of the same 25 known words). Its language-model row uses each fold's Step 10 setting.

| Decoding | Held-out signers: CER | Outside signers, known words: CER |
|---|---|---|
| Greedy | 20.2% (19.9%-20.6%) | 29.8% |
| Beam search | 22.4% (20.8%-25.1%) | 32.4% |
| Beam search + language model | 12.1% (11.0%-13.5%) | 22.1% |

## By person and word group (beam search + language model)

| Group | Clips | CER (range over models) | Words fully right |
|---|---|---|---|
| all | 50 | 22.6% (21.4%-25.2%) | 39.3% |
| emily | 50 | 22.6% (21.4%-25.2%) | 39.3% |
| known words | 25 | 22.1% (19.5%-24.8%) | 44.0% |
| new words | 25 | 23.1% (20.7%-25.6%) | 34.7% |

## Every clip (`step10_final.pt`)

| Signer | Word | Hand seen | Greedy | Beam search | + language model |
|---|---|---|---|---|---|
| emily | APPLE | 75% | APLEX | EAPLEXZ | APLEX |
| emily | BEACH | 96% | BEACH | BEACH | BEACH |
| emily | BIRTHDAY | 96% | BIRTHDAY | BIRTHDAY | BIRTHDAY |
| emily | BOOK | 90% | BOHP | BOHTP | BOP |
| emily | BREAD | 98% | BEAD | BEAD | BEAD |
| emily | CAKE | 93% | ECAE | ECAE | CAKE |
| emily | CHAIR | 93% | CHAIYAM | CHAYAM | CHAYA |
| emily | COFFEE | 97% | COFFEEO | COFFEEO | COFFEE |
| emily | COOKIE | 92% | ECOPAE | ECOPAE | COPAE |
| emily | CUP | 91% | CRP | CRP | CER |
| emily | DOOR | 87% | DOR | DOR | DOR |
| emily | FAMILY | 91% | FAMNLY | FAMNLY | FANLY |
| emily | FISH | 91% | FIH | FIH | FIJIH |
| emily | FOX | 79% | FO | FO | FO |
| emily | FROG | 85% | FROG | FROG | FROG |
| emily | GYM | 88% | GYN | GYN | GYN |
| emily | HAPPY | 93% | HAPY | HAPY | HAPPY |
| emily | HELLO | 77% | HELO | HELO | HELO |
| emily | HOUSE | 85% | HORSE | HORSEE | HORSE |
| emily | JAZZ | 92% | JAZZZ | JAZZZ | JAZZ |
| emily | JOKE | 92% | JOE | JOE | JOKE |
| emily | JUICE | 94% | UICAS | UICAS | JUICA |
| emily | JUMP | 95% | JUMP | JUMP | JUMP |
| emily | KEY | 74% | EKEY | EKEY | KEY |
| emily | KITTEN | 94% | ETTEN | ETTEN | ETTEN |
| emily | LOVE | 100% | PLOVO | PLOVEO | PLOVE |
| emily | MILK | 88% | SIG | SIG | SIG |
| emily | MONEY | 91% | SOSEY | SOSEY | SOSEY |
| emily | MOVIE | 87% | OWVIC | OWVIC | OVIC |
| emily | NO | 57% | NO | NO | NOO |
| emily | PHONE | 77% | HOE | HOE | HOE |
| emily | PIZZA | 90% | IZZZA | IZZZA | IZZA |
| emily | PLEASE | 95% | PLESALTEA | PLESALALTEA | PLEATEA |
| emily | PUZZLE | 87% | UZZZE | UZZZE | PUZZLE |
| emily | QUEEN | 92% | QUEN | QUEN | QUEEN |
| emily | QUILT | 82% | QUILT | QUILT | QUILT |
| emily | QUIZ | 93% | IZZ | IZZ | RIZZ |
| emily | RELAX | 96% | RELAX | RELAX | RELAX |
| emily | SCHOOL | 93% | CHOOL | CHOOLL | SCHOOL |
| emily | SEVEN | 87% | EVE | EVE | EVE |
| emily | SMILE | 90% | SILE | SNILE | SILE |
| emily | TAXI | 93% | TAXI | TEAXI | TAXI |
| emily | THANKS | 91% | ATHETXS | ATHESATXS | ATHEATS |
| emily | TRAIN | 93% | TRAIN | TRAIN | TRAIN |
| emily | TREE | 91% | TREE | TREE | TREE |
| emily | VIDEO | 95% | VIDEO | VIDEO | VIDEO |
| emily | WEB | 83% | WEB | WEB | WEB |
| emily | WINDOW | 94% | WINDEOW | WINDEOW | WINDOW |
| emily | YES | 76% | YES | YES | YES |
| emily | ZEBRA | 93% | PEBA | PEBA | PEBA |
