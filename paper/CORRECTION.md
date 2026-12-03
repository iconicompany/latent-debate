## Поправка к версии 2 (27.11.2026) / Correction in version 2

**Главный результат версии 1 не воспроизвёлся.** В версии 1 латентный дебат LoRA-экспертов дал F1 = 1,000 против 0,875 у всех способов голосования (опыт E4). При повторе на исправленном наборе (опыт E8b) дебат ухудшил решение: F1 0,923 у голосования без дебата против 0,795 после латентного дебата, ошибка индекса 1,2 против 11,7, в 33% пар (91 из 275) эксперт после дебата сменил верный ответ на неверный.

Причина: в наборе версии 1 было всего 18 различных ситуаций (3 навыка × 6 архетипов кандидата, размноженные с косметическими вариациями), поэтому классы разделялись идеально и F1 = 1,000 отражает распознавание корзины, а не пользу спора. Прежние метки мерили «блефует ли кандидат», а не его уровень; в E8b набор перелейблен рубрикой уровня.

Что остаётся в силе: описание механизма, наблюдение о читаемости ролей технаря и лидера и о нечитаемости аудитора в латенте (на прежнем наборе, без повторной проверки). Дальнейшие проверки обмена скрытыми состояниями между сторонами с разделёнными данными — в журнале опытов автора (E40–E45).

**The headline result of version 1 did not replicate.** Version 1 reported latent debate of LoRA experts at F1 = 1.000 versus 0.875 for all voting schemes (E4). On a corrected dataset (E8b) latent debate degraded the decision: F1 0.923 for voting without debate vs 0.795 after latent debate; index MAE 1.2 vs 11.7; in 33% of pairs (91 of 275) an expert switched from a correct to a wrong verdict. Cause: the version 1 dataset contained only 18 distinct situations (3 skills × 6 candidate archetypes), so classes were trivially separable and F1 = 1.000 reflects bucket recognition, not the benefit of debate.
