S06 – Enzym na pěti destičkách
Simulační úloha S06 · řešení patří do složky simulacni-uloha/ vašeho repozitáře · simulátor a data: data-S06.zip (rozbalit do simulacni-uloha/; simulátor k náhledu: simulator.py)

Laboratoř zavádí novou enzymatickou reakci. Enzym je drahý a zbývá ho přesně na 40 jamek. Recept má čtyři nastavitelné faktory: pH pufru, teplotu, koncentraci substrátu a dobu inkubace. Laborantka by postupovala tak, jak se to učila: vezme výchozí recept (pH 7, 37 °C, 10 mM substrátu, 30 minut), proměří osm hodnot prvního faktoru, nejlepší ponechá, pak druhý faktor, a tak dál (one factor at a time, OFAT). Vedoucí skupiny tvrdí, že to jde lépe – a chce na konci jeden recept a poctivé číslo, kolik produktu z něj bude příště.

Laboratoř je simulovaná. Simulátor počítá z jednoduchého kinetického modelu skutečný výtěžek a přidává k němu šum měření.

Co potřebujete vědět z enzymologie
Rychlost reakce roste se substrátem, ale při velkém přebytku substrátu enzym brzdí (substrátová inhibice). Každý enzym má optimum pH, mimo něj aktivita klesá.
Teplota působí dvojím směrem. Za tepla probíhá katalýza rychleji, ale enzym se zároveň rychleji nevratně denaturuje: aktivního enzymu ubývá tím rychleji, čím je tepleji, a to mnohem prudčeji, než roste rychlost katalýzy.
Produkt není věčný, pomalu se samovolně rozkládá (rychleji v zásaditém prostředí a za tepla).
Měří se množství produktu na konci inkubace v µM. Každá jamka má vlastní chybu (řádově 10 %) a všechny jamky jedné destičky sdílejí společnou odchylku (jiný den, jiná várka činidel, řádově 8 %).
Simulátor
simulator.py potřebuje jen NumPy. Recept jsou čtyři čísla v pořadí pH, teplota, substrat, doba, meze jsou v MEZE:

faktor	rozsah	jednotka
pH	5 až 9	–
teplota	20 až 70	°C
substrát	0,5 až 50	mM
doba inkubace	5 až 120	min
lab = Laborator(instance=0, seed_sumu=0) – laboratoř s enzymem instance (0 je hlavní, další čísla jsou jiné enzymy) a seedem šumu.
lab.zmer(recepty) – jedna destička: 1 až 8 receptů (pole (n, 4)), vrací n naměřených hodnot. Hlídá rozpočet 40 jamek a meze (rozpočet se počítá v jamkách: jedno měření = jedna jamka).
lab.zaznam – všechna měření: (číslo destičky, recept, hodnota).
pravy_vytezek(recepty, instance) – skutečný výtěžek bez šumu.
Pravidla laboratoře. Strategie, která navrhuje recepty, smí vidět jen výsledky lab.zmer a smí jich použít nejvýš 40. Funkce pravy_vytezek je „pravda jen pro vyhodnocení“: v laboratoři ji nikdo nezná, smíte ji použít až po skončení pokusu (jak dobrý je doporučený recept doopravdy, jak dobrý je odhad, a reference – nejlepší recept vůbec). Nesmí ale rozhodovat o tom, který recept, běh nebo seed odevzdáte: doporučení i odhad výtěžku musí vzniknout jen z naměřených hodnot. Model v docstringu si přečíst smíte, strategie se z něj ale učit nesmí. Jedno spuštění strategie je jeden pokus; pro statistiku ho opakujte s různými seedy šumu.

Úkol
Základní úloha
Měří se po jedné jamce a po každém měření víte výsledek (40 měření jedno po druhém). Najděte co nejlepší recept. Srovnejte postup laborantky (OFAT) s náhodným hledáním a aspoň dvěma metodami z kurzu. Výsledkem běhu je doporučený recept a hodnotí se jeho skutečný výtěžek vůči nejlepšímu možnému.

Nový požadavek
Vedoucí: „Jedna jamka denně je nesmysl. Destička má osm jamek, pipetujeme ráno, výsledky jsou druhý den. Máme pět dní. A na konci mi dejte jeden recept a číslo, kolik z něj bude – to číslo napíšu do grantové zprávy, tak ať sedí.“

Měří se tedy po dávkách: pět kol, v každém osm receptů navržených bez znalosti výsledků téhož kola. Odevzdává se jeden doporučený recept a odhad jeho výtěžku. Jak recept vyberete a jak číslo odhadnete (nejlepší jamka, model, opakované měření na úkor hledání…), je vaše rozhodnutí, které musíte obhájit.

Co má vaše práce ukázat
Férové srovnání metod při stejném rozpočtu 40 jamek: víc seedů šumu (aspoň 10–20), medián a rozptyl skutečného výtěžku, náhodné hledání jako baseline.
Jak si postup laborantky vede ve srovnání s ostatními metodami a proč – vysvětlení z krajiny výtěžku, ne jen číslo.
Co stál přechod na dávky po osmi a jak daleko je vámi hlášený odhad od skutečného výtěžku – systematicky, přes seedy.
Nezávislou kontrolu: přepočet doporučení bezšumovým simulátorem, dodržení mezí a rozpočtu z lab.zaznam, a jak víte, že vaše „nejlepší možné“ je opravdu nejlepší.
Platí závěr i pro jiné enzymy (instance=1…9)?
Vlastní experiment s jasnou otázkou, tabulkou nebo grafem a závěrem.
Otázky k zamyšlení
Dopadl by postup laborantky jinak, kdyby ladila faktory v jiném pořadí? Mohla to pořadí vědět předem?
Odpovídá naměřená hodnota vítězné jamky tomu, co recept dá při příštím opakování? Proč ano, nebo proč ne?
Vyplatí se obětovat část jamek na ověření doporučení? Co tím ztratíte a co získáte?
Pomáhá, nebo škodí, že jamky jedné destičky sdílejí společnou chybu?
Co odevzdáváte
Řešení patří do složky simulacni-uloha/ vašeho týmového repozitáře (šablona projektu). Archiv data-S06.zip obsahuje jen simulator.py; rozbalte ho přímo do této složky, vedle reseni.py. Simulátor neupravujte.

Kód, který jedním příkazem (uv run python simulacni-uloha/reseni.py) přepočítá všechny výsledky, tabulky a grafy do simulacni-uloha/vystupy/. Jak kód rozdělíte do funkcí a souborů, je na vás.
simulacni-uloha/README.md podle šablony: strategie (metody, kódování proměnných, jak vybíráte doporučení a odhadujete výtěžek), výsledky srovnání, interpretace a kontroly. Uveďte, co jste oproti zadání změnili a proč.
Testy (uv run pytest simulacni-uloha), mezi nimi aspoň jeden, který odhalí záměrně pokažené řešení (např. strategii, která překročí rozpočet nebo navrhne recept mimo meze).
Hodnotí se, co z výsledků vyčtete a jestli to umíte obhájit, ne shoda s nějakým referenčním číslem. U obhajoby počítejte s otázkou „co když“: malou změnou zadání (např. enzymu je jen na 24 jamek, nebo laboratoř smí pipetovat jen tři různé teploty, protože má tři termostaty), kterou musíte umět promítnout do strategie.

Náměty na rozšíření
Kontrolní jamka. Obětujte na každé destičce jednu jamku výchozímu receptu a dělte jí ostatní. Pomůže to?
Jiný rozpočet. Jak se pořadí metod změní při 24 nebo 80 jamkách?
Produktivita. Co když laboratoř nechce co nejvíc produktu, ale co nejvíc produktu za hodinu (včetně 20 minut přípravy destičky)? Kde pak leží nejlepší doba inkubace?
Robustní recept. Termostat drží teplotu jen na ±1 °C a pufr pH na ±0,1. Který recept je nejlepší v průměru přes tyto odchylky?