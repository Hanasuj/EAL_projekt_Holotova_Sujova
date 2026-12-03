# Simulačná úloha S06 – Enzým na piatich doštičkách

*English copy: [README.en.md](README.en.md).*

Spustenie: `uv run python simulacni-uloha/reseni.py` (asi 2 minúty; vytvorí všetko v `simulacni-uloha/vystupy/`, vybrané riešenie do `vystupy/reseni.json`), kontroly: `uv run pytest simulacni-uloha`.

Všetky čísla v tomto README sú prepísané z `vystupy/tabulky.md`, ktorý `reseni.py` generuje. Dva po sebe idúce behy dávajú zhodný súbor.

## Zhrnutie

- **Postup laborantky (OFAT) dosiahne medián 52 % najlepšieho možného výťažku**, menej než náhodné hľadanie (62 %). Príčinou je jediná silná interakcia v krajine, teplota × doba, a poradie, v ktorom ich OFAT ladí.
- **Bayesovská optimalizácia dosiahne po dávkach 90 %** (kvartily 83–94 %) a je najlepšia na všetkých desiatich enzýmoch.
- **Prechod na dávky po osem stál bayesovskú optimalizáciu asi 4,6 percentuálneho bodu**; pri ostatných metódach je rozdiel v rámci rozptylu.
- **Nameraná hodnota víťaznej jamky nadhodnocuje skutočný výťažok o 17–25 %** pri metódach, ktoré konvergujú. Odhad z modelu má mediánovú chybu +4 % a typickú odchýlku asi 5 %.

## Úloha a premenné

| Faktor | Rozsah | Jednotka |
|---|---|---|
| pH | 5 – 9 | – |
| teplota | 20 – 70 | °C |
| substrát | 0,5 – 50 | mM |
| doba inkubácie | 5 – 120 | min |

- **Cieľ:** čo najväčšie množstvo produktu (µM) na konci inkubácie. Hodnotí sa skutočný (bezšumový) výťažok odporúčaného receptu ako podiel najlepšieho možného.
- **Rozpočet:** 40 jamiek. Základná úloha meria po jednej jamke, nová požiadavka po piatich doskách s ôsmimi jamkami, navrhnutými bez znalosti výsledkov tej istej dosky.
- **Výstup:** jeden recept a odhad jeho výťažku.
- **Šum:** multiplikatívny; každá jamka asi 10 %, celá doska spoločne asi 8 %. Každé volanie `lab.zmer` je nová doska, takže v základnej úlohe má každé meranie aj vlastnú chybu dosky (spolu asi 12,8 %).
- **Kódovanie:** stratégie pracujú v jednotkovej kocke [0, 1]⁴ (lineárne škálovanie). Po prevode späť sa recept oreže na medze, takže obmedzenia sú splnené konštrukciou; netreba pokutu.
- **Konvencia šablóny:** cieľ sa minimalizuje, účelová funkcia je preto −nameraný výťažok.

## Metódy a nastavenie

Všetky štyri metódy sú zo zoznamu metód kurzu a všetky bežia v oboch režimoch s rovnakým rozpočtom.

| Metóda | Ako hľadá | Odporúčanie | Hlásené číslo |
|---|---|---|---|
| OFAT | faktor po faktore od východiskového receptu, 8 rovnomerných hodnôt, najlepšia sa ponechá (32 jamiek) | výsledný recept | geometrický priemer 8 opakovaní výsledného receptu |
| Náhodné hľadanie | 40 rovnomerne náhodných receptov | jamka s najvyššou hodnotou | hodnota tejto jamky |
| Evolučná stratégia (μ, 8) | generácia = jedna doska, 4 generácie od východiskového receptu, krok sa zmenšuje ×0,8 | stred vybraných potomkov | geometrický priemer 8 opakovaní stredu |
| Bayesovská optimalizácia | gaussovský proces na logaritme výťažku, akvizícia UCB | zmeraný recept s najvyššou predpoveďou modelu | predpoveď modelu |

Podrobnosti hlavnej metódy (`s06_model.py`, `s06_strategie.py`):

- **Logaritmus výťažku.** Šum je multiplikatívny, v logaritme je aditívny a rovnako veľký všade. Pätina priestoru má výťažok pod 1 µM (minimum asi 10⁻⁴⁷), preto sa hodnoty pred logaritmom orežú zdola na 2 % doterajšieho maxima.
- **Chyba dosky v modeli.** Kovariancia = hladké jadro Matérn 5/2 s vlastnou dĺžkou pre každý faktor + šum jamky + spoločný šum pre jamky tej istej dosky. Predpovedá sa len hladká časť.
- **Veľkosť šumu** je pevná podľa textu zadania (10 % a 8 %), nie podľa parametrov simulátora.
- **Prvá doska:** východiskový recept a 7 bodov latinskej hyperkocky.
- **Dávka ôsmich bodov:** po výbere bodu model predstiera, že vyšla jeho predpoveď; neistota v okolí klesne a ďalší bod padne inde.
- **Knižnice:** `scipy.linalg`, `scipy.optimize` (vierohodnosť), `scipy.stats.qmc`; evolučná stratégia a OFAT sú napísané v NumPy.

### Ladenie nastavení (enzýmy 1–3)

Nastavenia sa volia len na enzýmoch 1–3 (dávky, seedy 100–109) podľa pravidiel určených vopred; výsledky sa hlásia na enzýme 0 a enzýmoch 4–9, ktoré ladenie nevidelo.

- **Evolučná stratégia:** najvyšší medián výťažku → počiatočný krok 0,25, μ = 2 (68,7 %; ostatné nastavenia 55–63 %).
- **Bayesovská optimalizácia:** z nastavení, ktoré strácajú najviac 2 percentuálne body oproti najlepšiemu, to s najmenšou chybou hláseného čísla → kappa = 2,0 a 0 opakovaní (88,7 %, chyba 6,5 %).
- Zvolená kappa je na hornom okraji mriežky; mriežku sme po ladení nerozširovali.
- Celá tabuľka ladenia je vo `vystupy/ladenie.csv`.

## Výsledky

### Porovnanie metód (enzým 0, 50 seedov, % najlepšieho možného výťažku)

Tabuľka A používa vlastné pravidlo odporúčania každej metódy. Tabuľka B dáva všetkým metódam rovnaké pravidlo (model preložený ich 40 meraniami vyberie recept), takže rozdiel v B pochádza len z toho, kde metóda merala.

| Metóda | Režim | A: medián | A: Q1 – Q3 | B: medián | B: Q1 – Q3 |
|---|---|---|---|---|---|
| OFAT | postupne | 52,7 | 50,5 – 53,8 | 53,5 | 47,8 – 53,8 |
| OFAT | dávky | 52,0 | 49,9 – 53,8 | 52,0 | 49,0 – 53,8 |
| Náhodné | postupne | 59,1 | 53,3 – 74,5 | 59,6 | 53,3 – 74,5 |
| Náhodné | dávky | 62,4 | 52,9 – 74,5 | 62,4 | 53,4 – 74,5 |
| ES (μ, 8) | postupne | 57,9 | 52,3 – 66,5 | 64,8 | 56,2 – 71,7 |
| ES (μ, 8) | dávky | 61,4 | 52,0 – 71,1 | 64,7 | 56,3 – 73,2 |
| Bayes. opt. | postupne | 94,2 | 90,8 – 96,2 | 94,2 | 90,8 – 96,2 |
| Bayes. opt. | dávky | 89,6 | 82,7 – 94,1 | 89,6 | 82,7 – 94,1 |

Všetkých 400 behov dodržalo rozpočet, režim aj medze. Východiskový recept sám dáva 39,1 %.

![Porovnanie metód](vystupy/porovnanie.png)

![Konvergencia](vystupy/konvergencia.png)

Graf konvergencie ukazuje najvyšší skutočný výťažok medzi doteraz zmeranými receptami, nie najvyššiu nameranú hodnotu (tá rastie aj šťastím).

### Cena prechodu na dávky

| Metóda | Postupne | Dávky | Rozdiel (A) | Rozdiel (B) |
|---|---|---|---|---|
| OFAT | 52,7 | 52,0 | −0,7 | −1,5 |
| Náhodné | 59,1 | 62,4 | +3,3 | +2,8 |
| ES (μ, 8) | 57,9 | 61,4 | +3,4 | −0,1 |
| Bayes. opt. | 94,2 | 89,6 | −4,6 | −4,6 |

### Hlásené číslo voči skutočnému výťažku (dávky)

| Metóda | Odhad | Medián chyby | Q1 – Q3 | Medián \|chyby\| |
|---|---|---|---|---|
| OFAT | 8 opakovaní | −0,4 % | −5,4 – +7,0 % | 6,7 % |
| OFAT | víťazná jamka | +19,0 % | +13,0 – +25,6 % | 17,4 % |
| Náhodné | víťazná jamka | 0,0 % | −5,2 – +9,3 % | 7,3 % |
| ES (μ, 8) | 8 opakovaní | −0,4 % | −5,4 – +7,0 % | 6,7 % |
| ES (μ, 8) | víťazná jamka | +17,3 % | +8,5 – +23,8 % | 16,2 % |
| Bayes. opt. | model | +4,2 % | −0,3 – +11,3 % | 5,3 % |
| Bayes. opt. | víťazná jamka | +17,4 % | +11,1 – +26,4 % | 16,0 % |

![Chyba hláseného čísla](vystupy/odhady.png)

V postupnom režime má odhad z 8 opakovaní typickú chybu 3,2 % (každé opakovanie je vlastná doska) a model bayesovskej optimalizácie 2,9 %. OFAT a ES majú po dávkach rovnaké čísla: šum laboratória závisí len od poradia volaní, a obe metódy merajú opakovania na piatej doske, takže dostanú tie isté násobky šumu.

### OFAT vo všetkých 24 poradiach (dávky)

| Skupina poradí | Počet | Medián | Rozsah mediánov | Bez šumu |
|---|---|---|---|---|
| teplota pred dobou | 12 | 53,1 % | 52,0 – 53,7 % | 53,8 % |
| doba pred teplotou | 12 | 81,4 % | 77,3 – 85,2 % | 88,1 – 92,9 % |

Poradie zo zadania (pH → teplota → substrát → doba) dáva 52,0 %. Druhý prechod pH namiesto opakovaní nepomôže (51,9 %). Všetky poradia sú vo `vystupy/ofat_poradie.csv`.

![OFAT v krajine teplota × doba](vystupy/ofat_mapa.png)

### Ostatné enzýmy (dávky, 10 seedov, medián % optima)

| Enzým | Úloha | OFAT | Náhodné | ES (μ, 8) | Bayes. opt. |
|---|---|---|---|---|---|
| 1 | ladiaci | 63,1 | 57,3 | 53,2 | 90,3 |
| 2 | ladiaci | 58,4 | 59,3 | 52,2 | 89,6 |
| 3 | ladiaci | 48,2 | 56,9 | 63,9 | 87,6 |
| 4 | nevidený | 62,4 | 64,2 | 57,2 | 91,3 |
| 5 | nevidený | 53,7 | 68,1 | 64,6 | 88,9 |
| 6 | nevidený | 60,0 | 65,9 | 60,6 | 91,8 |
| 7 | nevidený | 50,6 | 67,8 | 63,1 | 92,2 |
| 8 | nevidený | 58,7 | 56,1 | 58,3 | 92,9 |
| 9 | nevidený | 63,1 | 66,5 | 62,5 | 89,3 |

### Vlastný experiment: oplatí sa obetovať jamky na overenie?

Otázka: koľko jamiek poslednej dosky má hlavná metóda venovať opakovaniam kandidáta (určeného pred zmeraním tejto dosky)? Enzým 0, dávky, 50 seedov.

| Opakovaní | Výťažok (medián, Q1 – Q3) | Medián chyby čísla | Medián \|chyby\| |
|---|---|---|---|
| 0 | 89,6 % (82,7 – 94,1) | +4,2 % | 5,3 % |
| 2 | 90,9 % (84,5 – 95,0) | +4,2 % | 5,7 % |
| 4 | 91,5 % (81,2 – 96,1) | +3,9 % | 7,2 % |
| 8 | 87,3 % (75,8 – 92,4) | +2,4 % | 4,7 % |

![Opakovania](vystupy/repliky.png)

Záver: 0 až 4 opakovania sú vo výťažku nerozlíšiteľné a číslo nespresnia. Celá doska opakovaní zníži chybu čísla asi o pol percentuálneho bodu a jeho nadhodnotenie na polovicu, ale stojí asi 2 percentuálne body výťažku. Opakovania na jednej doske nedokážu odstrániť jej spoločnú chybu 8 %, preto pomáhajú tak málo; model už využíva všetkých 40 jamiek. Ladenie na enzýmoch 1–3 vybralo 0 opakovaní a enzým 0 tú voľbu nevyvracia.

### Iný rozpočet (dávky, enzým 0, 20 seedov)

| Jamiek | Dosiek | OFAT | Náhodné | ES (μ, 8) | Bayes. opt. |
|---|---|---|---|---|---|
| 24 | 3 | 43,3 | 51,3 | 43,8 | 76,8 |
| 40 | 5 | 50,5 | 63,5 | 60,7 | 91,5 |
| 80 | 10 | 50,5 | 74,3 | 79,2 | 96,3 |

Riadok 40 sa od hlavnej tabuľky mierne líši, lebo používa 20 seedov namiesto 50. Poradie metód sa nemení okrem evolučnej stratégie, ktorá pri 80 jamkách predbehne náhodné hľadanie. OFAT z väčšieho rozpočtu nič nezíska (ďalšie jamky sú len opakovania) a pri 24 jamkách sa na štvrtý faktor vôbec nedostane.

## Interpretácia

### Krajina výťažku

Najlepší recept pre enzým 0 je pH 6,49, 32,7 °C, 8,94 mM, 120 min (393,7 µM). Krajina má jediný vrchol, veľké mŕtve zóny (nad 50 °C a nad pH 8 takmer nulový výťažok) a jednu silnú interakciu: **čím dlhšia inkubácia, tým nižšia optimálna teplota**, lebo teplý enzým je rýchly, ale rýchlo denaturuje. Pre 30 minút je najlepších asi 40 °C, pre 120 minút 33 °C. Substrát je takmer nezávislý od ostatných faktorov a nad 5 mM na ňom málo záleží.

### Prečo OFAT dopadne zle

Laborantka ladí teplotu pri 30 minútach a vyberie 41 °C. Pri tejto teplote enzým do hodiny odumrie, takže predĺženie doby už nepomôže a postup skončí na nesprávnej strane hrebeňa (54 % bez šumu). Keby ladila dobu pred teplotou, dostala by 88–93 % bez šumu a 77–85 % so šumom.

- **Dopadlo by iné poradie inak?** Áno; rozhoduje len vzájomné poradie teploty a doby.
- **Mohla to vedieť vopred?** Z dát nie. Enzymológia napovedá, že teplota a doba spolu súvisia, čo je dôvod ladiť ich spoločne, nie dôvod pre konkrétne poradie.
- OFAT je horší než náhodné hľadanie, hoci dobrá oblasť je malá (nad 80 % optima je 0,3 % objemu), lebo náhodné hľadanie aspoň občas trafí kombináciu nízkej teploty a dlhej doby.

### Odpovede na otázky zo zadania

- **Zodpovedá hodnota víťaznej jamky ďalšiemu opakovaniu?** Nie. Výber maxima vyberá aj šťastný šum: +17 až +25 % pri metódach, ktoré konvergujú (veľa takmer rovnako dobrých jamiek súťaží). Pri náhodnom hľadaní je skreslenie malé, lebo jamky sa líšia hlavne skutočným výťažkom.
- **Oplatí sa obetovať jamky na overenie?** Pre metódu s modelom skôr nie (vlastný experiment). Pre metódy bez modelu áno: 8 opakovaní dá nezaujatý odhad s chybou 6,7 % po dávkach a 3,2 % postupne.
- **Pomáha alebo škodí spoločná chyba dosky?** Pomáha pri porovnávaní receptov na jednej doske (spoločný faktor sa vykráti; to je pravdepodobný dôvod, prečo náhodnému hľadaniu a ES dávky neuškodili). Škodí absolútnemu číslu: opakovania na jednej doske ostanú pri 8 %.
- **Platí záver pre iné enzýmy?** Áno. Bayesovská optimalizácia je najlepšia na všetkých deviatich (87,6–92,9 %), aj na šiestich, ktoré ladenie nevidelo. Poradie OFAT, náhodného hľadania a ES sa medzi enzýmami mení.

### Slabé miesta

- Hlásené číslo hlavnej metódy je mierne optimistické (medián +4 %): aj predpoveď modelu v jeho vlastnom maxime je výber maxima.
- Evolučná stratégia je pri 40 jamkách na úrovni náhodného hľadania; štyri generácie nestačia na cestu od východiskového receptu k dlhým dobám inkubácie.
- Rozdiely v cene dávok okrem bayesovskej optimalizácie sú menšie než rozptyl medzi seedmi.

## Kontroly

- **Prepočet bez šumu:** `kontrola` vyhodnotí odporúčaný recept funkciou `pravy_vytezek`; stratégia ju nevidí.
- **Rozpočet, režim a medze zo záznamu:** `audit` kontroluje `lab.zaznam` každého z 2 970 behov (najviac 40 jamiek, v dávkach 5 dosiek po najviac 8, postupne 40 dosiek po 1, recepty v medziach). Porušení: 0.
- **Je „najlepšie možné“ naozaj najlepšie?** Dva nezávislé globálne štarty sa zhodujú na 10⁻¹³; hustá vzorka 65 536 bodov ho neprekoná; substrát sedí s analytickou hodnotou √(Km·Ki); doba je na hornej medzi. Platí pre všetkých 10 enzýmov (`vystupy/referencia.csv`).
- **Stratégia sa neučí z pravdy:** `s06_strategie.py` a `s06_model.py` neimportujú simulátor a test to overuje zo zdrojového kódu.
- **Výber uloženého riešenia:** beh hlavnej metódy s mediánovým hláseným odhadom, bez pohľadu na kontrolu. Uložené: pH 6,38, 32,2 °C, 13,2 mM, 119 min; hlásených 368 µM, skutočných 378 µM (96 % optima).
- **Testy (23):** uložené riešenie sa prepočíta; recept mimo medzí, 41. jamka, viac jamiek naraz v postupnom režime a šiesta doska sú odhalené; každá metóda v každom režime dodrží pravidlá; rovnaký seed dá rovnaký záznam; rozpočet 24 jamiek funguje.

## Zmeny oproti zadaniu a vlastné rozhodnutia

- **OFAT:** 8 zvyšných jamiek sú opakovania výsledného receptu (zadanie ich nešpecifikuje).
- **Odhad výťažku** mieri na skutočný výťažok, teda medián budúcich jamiek. Priemer budúcich jamiek je o 0,8 % vyšší a jedna budúca jamka sa rozptýli asi o −22 až +29 %.
- **Východiskový recept** je súčasťou prvej dosky bayesovskej optimalizácie (pozná ho aj laborantka).
- **Ladenie na enzýmoch 1–3** s pravidlom určeným vopred; enzým 0 sa na ladenie nepoužil.
- **Dve tabuľky odporúčaní** (vlastné a spoločné pravidlo), aby sa oddelilo hľadanie od výberu.
- **Rozšírenie:** iný rozpočet (24 a 80 jamiek).

## Čo ak

- **Len 24 jamiek:** kód má rozpočet ako parameter; výsledky sú v tabuľke vyššie. OFAT po dávkach stihne len tri faktory.
- **Len tri termostaty:** teplota by sa volila z najviac troch hodnôt na celý pokus. V stratégii by sa kandidátske body obmedzili na tieto hodnoty; tri úrovne sú minimum, aby model zachytil zakrivenie.
- **Produktivita namiesto výťažku:** zmenila by sa len účelová funkcia (produkt delený dobou + 20 min); optimum doby by prešlo z hornej medze dovnútra.

## Použitie AI

Rozbor zadania, plán, kód, testy a text tohto README vznikli s agentom Claude Code. Overenie: všetky čísla generuje `reseni.py` a dva behy dávajú zhodné tabuľky; pravidlá laboratória kontroluje audit záznamu a testy; referenčné optimum má nezávislé kontroly uvedené vyššie. Pracovné podklady v angličtine sú v `docs/`.
