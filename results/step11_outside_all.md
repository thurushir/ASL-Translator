# Outside-signer test (2026-12-10)

150 clips (one per word) from 3 people outside the team, who never trained the model. Each clip decoded by the 3 final models (`step10_final.pt`, `step10_seed1_final.pt`, `step10_seed2_final.pt`); mean over the 3, range in brackets. Language model setting (1.5, 1.5), fixed in Step 10 before this test. Lower CER is better.

| Decoding | CER (range over models) | Words fully right | Known words: CER | New words: CER |
|---|---|---|---|---|
| Greedy | **27.4%** (25.9%-29.8%) | 23.8% | 25.1% | 29.5% |
| Beam search | **28.7%** (26.6%-32.2%) | 22.2% | 26.7% | 30.5% |
| Beam search + language model | **18.3%** (16.0%-20.9%) | 45.3% | 17.0% | 19.6% |

Known words (25): APPLE, BIRTHDAY, BOOK, COFFEE, FAMILY, FOX, GYM, HELLO, JAZZ, JUICE, JUMP, KEY, LOVE, MILK, NO, PIZZA, PLEASE, QUEEN, QUIZ, SCHOOL, TAXI, THANKS, VIDEO, WEB, YES. New words (25): BEACH, BREAD, CAKE, CHAIR, COOKIE, CUP, DOOR, FISH, FROG, HAPPY, HOUSE, JOKE, KITTEN, MONEY, MOVIE, PHONE, PUZZLE, QUILT, RELAX, SEVEN, SMILE, TRAIN, TREE, WINDOW, ZEBRA.

## Compared with our held-out signers, same known words

Held-out signer = each of the three of us scored by a model trained without us (Step 10, 3 runs, 225 clips of the same 25 known words). Its language-model row uses each fold's Step 10 setting.

| Decoding | Held-out signers: CER | Outside signers, known words: CER |
|---|---|---|
| Greedy | 20.2% (19.9%-20.6%) | 25.1% |
| Beam search | 22.4% (20.8%-25.1%) | 26.7% |
| Beam search + language model | 12.1% (11.0%-13.5%) | 17.0% |

## By person and word group (beam search + language model)

| Group | Clips | CER (range over models) | Words fully right |
|---|---|---|---|
| all | 150 | 18.3% (16.0%-20.9%) | 45.3% |
| emily | 50 | 22.6% (21.4%-25.2%) | 39.3% |
| may | 50 | 16.2% (10.7%-22.2%) | 50.0% |
| riya | 50 | 16.1% (10.7%-19.2%) | 46.7% |
| known words | 75 | 17.0% (13.0%-20.6%) | 51.1% |
| new words | 75 | 19.6% (18.7%-21.2%) | 39.6% |

## Every clip (`step10_final.pt`)

| Signer | Word | Hand seen | Greedy | Beam search | + language model |
|---|---|---|---|---|---|
| emily | APPLE | 75% | APLEX | EAPLEXZ | APLEX |
| may | APPLE | 99% | APE | APE | APPLE |
| riya | APPLE | 83% | APLED | APLED | APPLED |
| emily | BEACH | 96% | BEACH | BEACH | BEACH |
| may | BEACH | 100% | BEACHA | BEACHA | BEACH |
| riya | BEACH | 81% | BESOCH | BESOCH | BESCH |
| emily | BIRTHDAY | 96% | BIRTHDAY | BIRTHDAY | BIRTHDAY |
| may | BIRTHDAY | 99% | ABIRTHDAY | ABIRTHDAY | ABIRTHDAY |
| riya | BIRTHDAY | 90% | BIRTHOOODAY | BIRTHOOODAY | BIRTHODAY |
| emily | BOOK | 90% | BOHP | BOHTP | BOP |
| may | BOOK | 100% | OOK | OOK | BOOK |
| riya | BOOK | 78% | BOOK | ZBOOK | BOOK |
| emily | BREAD | 98% | BEAD | BEAD | BEAD |
| may | BREAD | 100% | OBEAD | OBEAD | BEAD |
| riya | BREAD | 81% | BEAD | BEAD | BEAD |
| emily | CAKE | 93% | ECAE | ECAE | CAKE |
| may | CAKE | 97% | CARE | ACARE | CARE |
| riya | CAKE | 77% | CAKE | CAKE | CAKE |
| emily | CHAIR | 93% | CHAIYAM | CHAYAM | CHAYA |
| may | CHAIR | 99% | CHAIRA | CHAIRA | CHAIR |
| riya | CHAIR | 82% | CHAIRZ | CHAIRZ | CHAIR |
| emily | COFFEE | 97% | COFFEEO | COFFEEO | COFFEE |
| may | COFFEE | 100% | COFFE | COFFE | COFFEE |
| riya | COFFEE | 82% | OFEZ | OFER | OFFER |
| emily | COOKIE | 92% | ECOPAE | ECOPAE | COPAE |
| may | COOKIE | 100% | ACOOUKIE | ACOOUKIE | ACOOKIE |
| riya | COOKIE | 88% | OOKIE | OOKIE | OOKIE |
| emily | CUP | 91% | CRP | CRP | CER |
| may | CUP | 100% | CRP | CRP | CUR |
| riya | CUP | 77% | CUP | CUP | CUP |
| emily | DOOR | 87% | DOR | DOR | DOR |
| may | DOOR | 99% | ADORA | ADORA | ADORA |
| riya | DOOR | 73% | OR | OR | DOR |
| emily | FAMILY | 91% | FAMNLY | FAMNLY | FANLY |
| may | FAMILY | 99% | AFAMIY | AFAMILY | AFAMILY |
| riya | FAMILY | 86% | FAMILY | FAMILYE | FAMILY |
| emily | FISH | 91% | FIH | FIH | FIJIH |
| may | FISH | 99% | AFIH | AFIHH | AFI |
| riya | FISH | 82% | FIH | FIH | FISH |
| emily | FOX | 79% | FO | FO | FO |
| may | FOX | 97% | PFOX | PFOX | FOX |
| riya | FOX | 76% | FOX | FOX | FOX |
| emily | FROG | 85% | FROG | FROG | FROG |
| may | FROG | 100% | FROG | FROG | FROG |
| riya | FROG | 75% | FUOG | FUOG | FROG |
| emily | GYM | 88% | GYN | GYN | GYN |
| may | GYM | 99% | AGYM | AGYM | AGY |
| riya | GYM | 78% | GYM | GYM | GYM |
| emily | HAPPY | 93% | HAPY | HAPY | HAPPY |
| may | HAPPY | 98% | HAPY | HAPY | HAPPY |
| riya | HAPPY | 85% | HAPYS | HAPYSC | HAPPY |
| emily | HELLO | 77% | HELO | HELO | HELO |
| may | HELLO | 100% | HELE | HHHELE | HELE |
| riya | HELLO | 80% | HELLO | HELLO | HELLO |
| emily | HOUSE | 85% | HORSE | HORSEE | HORSE |
| may | HOUSE | 100% | HOUSE | HHOUSE | HOUSE |
| riya | HOUSE | 79% | HOOREO | HOOREO | HORE |
| emily | JAZZ | 92% | JAZZZ | JAZZZ | JAZZ |
| may | JAZZ | 98% | JJA | JJA | SA |
| riya | JAZZ | 65% | JAX | JAX | JAP |
| emily | JOKE | 92% | JOE | JOE | JOKE |
| may | JOKE | 100% | JOKE | JOOKE | JOKE |
| riya | JOKE | 85% | EJOOKER | EJOOKE | EJOOKER |
| emily | JUICE | 94% | UICAS | UICAS | JUICA |
| may | JUICE | 98% | AUICE | AUICE | AQUICE |
| riya | JUICE | 86% | UICE | UICE | ICE |
| emily | JUMP | 95% | JUMP | JUMP | JUMP |
| may | JUMP | 98% | JJDUM | JJDUM | JUMP |
| riya | JUMP | 80% | UMZE | JUMZE | EUME |
| emily | KEY | 74% | EKEY | EKEY | KEY |
| may | KEY | 100% | AREY | AREY | AREY |
| riya | KEY | 78% | KEYA | KEYA | KEY |
| emily | KITTEN | 94% | ETTEN | ETTEN | ETTEN |
| may | KITTEN | 100% | KITEN | KITEN | KITTEN |
| riya | KITTEN | 91% | KITEND | KITEND | KITTEND |
| emily | LOVE | 100% | PLOVO | PLOVEO | PLOVE |
| may | LOVE | 97% | ALLOVE | ALLOVE | ALLOVE |
| riya | LOVE | 77% | ALOVE | ALOVE | ALLOVE |
| emily | MILK | 88% | SIG | SIG | SIG |
| may | MILK | 99% | MILRUA | MILRUA | MILK |
| riya | MILK | 81% | MILK | MILK | MILK |
| emily | MONEY | 91% | SOSEY | SOSEY | SOSEY |
| may | MONEY | 100% | ONEY | ONEY | MONEY |
| riya | MONEY | 76% | MONEY | MONEY | MONEY |
| emily | MOVIE | 87% | OWVIC | OWVIC | OVIC |
| may | MOVIE | 100% | OVIE | OVIE | OVIE |
| riya | MOVIE | 79% | OVIE | OVIE | MOVIED |
| emily | NO | 57% | NO | NO | NOO |
| may | NO | 100% | NO | NO | NOO |
| riya | NO | 58% | O | O | O |
| emily | PHONE | 77% | HOE | HOE | HOE |
| may | PHONE | 100% | AHONE | AHHONE | AHONE |
| riya | PHONE | 84% | HONE | HONE | HONE |
| emily | PIZZA | 90% | IZZZA | IZZZA | IZZA |
| may | PIZZA | 98% | PIA | PIA | PIA |
| riya | PIZZA | 69% | IA | PIA | PIA |
| emily | PLEASE | 95% | PLESALTEA | PLESALALTEA | PLEATEA |
| may | PLEASE | 96% | PLEASE | PLEASE | PLEASE |
| riya | PLEASE | 89% | PLEAE | PLEAE | PLEASE |
| emily | PUZZLE | 87% | UZZZE | UZZZE | PUZZLE |
| may | PUZZLE | 100% | QULE | QULE | QUE |
| riya | PUZZLE | 75% | QUZLEZ | QUZLEZ | ULE |
| emily | QUEEN | 92% | QUEN | QUEN | QUEEN |
| may | QUEEN | 100% | QUEEN | QUEEN | QUEEN |
| riya | QUEEN | 85% | QUEEN | QUEEND | QUEEN |
| emily | QUILT | 82% | QUILT | QUILT | QUILT |
| may | QUILT | 100% | QUIT | QUIT | QUIT |
| riya | QUILT | 79% | QUILKT | QUILKT | QUILT |
| emily | QUIZ | 93% | IZZ | IZZ | RIZZ |
| may | QUIZ | 100% | QUI | QUI | QUIZ |
| riya | QUIZ | 74% | QUI | QUI | QUID |
| emily | RELAX | 96% | RELAX | RELAX | RELAX |
| may | RELAX | 100% | ARELLAXO | ARELLAXO | ARELAX |
| riya | RELAX | 82% | ERELLAXZ | ERELLAXZ | RELAX |
| emily | SCHOOL | 93% | CHOOL | CHOOLL | SCHOOL |
| may | SCHOOL | 98% | SCHOOLA | SSCHOOLA | SCHOOLA |
| riya | SCHOOL | 87% | AECHOL | EAECHHOOL | AECHOOL |
| emily | SEVEN | 87% | EVE | EVE | EVE |
| may | SEVEN | 99% | ASEVEEN | ASEVEEN | ASSEVEN |
| riya | SEVEN | 85% | EVEND | EVEND | EVEN |
| emily | SMILE | 90% | SILE | SNILE | SILE |
| may | SMILE | 100% | ASIEP | ASIEP | ASIE |
| riya | SMILE | 87% | MILE | MILE | MILE |
| emily | TAXI | 93% | TAXI | TEAXI | TAXI |
| may | TAXI | 97% | ATAXI | ATAXI | ATAXI |
| riya | TAXI | 78% | TAXI | TAXI | TAXI |
| emily | THANKS | 91% | ATHETXS | ATHESATXS | ATHEATS |
| may | THANKS | 94% | ATHANRSD | ATTHANRSD | ATHANKS |
| riya | THANKS | 91% | THAN | THAN | THANE |
| emily | TRAIN | 93% | TRAIN | TRAIN | TRAIN |
| may | TRAIN | 100% | ATRAIN | ATRAIN | ATRAIN |
| riya | TRAIN | 83% | PRAIND | PRAIND | RAIN |
| emily | TREE | 91% | TREE | TREE | TREE |
| may | TREE | 100% | ATRE | ATRE | ATRE |
| riya | TREE | 84% | REK | EREK | RED |
| emily | VIDEO | 95% | VIDEO | VIDEO | VIDEO |
| may | VIDEO | 99% | VIEO | VIEO | VIDEO |
| riya | VIDEO | 89% | VIDEOG | VIDEOG | IDEO |
| emily | WEB | 83% | WEB | WEB | WEB |
| may | WEB | 100% | AWEBA | AWEBA | AWEB |
| riya | WEB | 76% | WEB | WEB | WEB |
| emily | WINDOW | 94% | WINDEOW | WINDEOW | WINDOW |
| may | WINDOW | 100% | WIDEW | WIDEOW | WIDEW |
| riya | WINDOW | 84% | WINDOWA | WINDOWA | WINDOWA |
| emily | YES | 76% | YES | YES | YES |
| may | YES | 100% | YES | YES | YES |
| riya | YES | 82% | YESR | YESR | YESER |
| emily | ZEBRA | 93% | PEBA | PEBA | PEBA |
| may | ZEBRA | 100% | EBA | EBA | EBA |
| riya | ZEBRA | 80% | ZEBALD | ZEBAD | ZEBA |
