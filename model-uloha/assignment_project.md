Projekt z optimalizace
V týmu nejvýš tří lidí (klidně i dva nebo sami) si vyberete dvě úlohy z nabídky – jednu modelovou a jednu simulační – a zapojíte se do společné black-box soutěže. Na každé úloze ukážete, jak známou metodu upravit na nový požadavek z praxe a co to stojí.

Nabídka úloh →   Bonusy →   Black-box soutěž →

O co jde
Každá úloha z nabídky má stejnou stavbu:

Základní úloha. Známá úloha, kterou umíte zformulovat a vyřešit (nejmenší čtverce, LP, přiřazení, ladění parametrů simulace…).
Nový požadavek. Praxe chce něco navíc: nezápornost, bezpečnostní mez, zákaz určitých kombinací, férovost, odolnost vůči šumu…
Změna úlohy. Požadavek vložíte přímo do optimalizační úlohy – do modelu nebo do účelové funkce –, ne dodatečnou úpravou hotového výsledku.
Ověření. Zjistíte, co požadavek stál v původním cíli, co přinesl a jestli je úloha vůbec splnitelná. Výsledek ověříte nezávisle na tom, co tvrdí řešič nebo optimalizátor.
Úlohy jsou ze dvou skupin:

M – modelová úloha: přesný matematický model a řešič (LP, QP, nejmenší čtverce s omezeními, MILP; typicky CVXPY). Řešič vrátí optimum, které se dá ověřit.
S – simulační úloha: dostanete simulátor, který k zadaným parametrům vrátí výsledek, ale ne vzorec ani gradient (černá skříňka). Hledáte metodami bez gradientu z přednášek a smíte použít i hotové knihovny, např. cma, optuna nebo scipy.optimize. Důležité je metody férově srovnat se stejným rozpočtem vyhodnocení.
K tomu se všechny týmy utkají v black-box soutěži: dostanete tři skryté funkce (2, 20 a 2000 proměnných) a napíšete řešič, který s omezeným počtem vyhodnocení najde co nejlepší bod. Logiku optimalizace píšete sami – na rozdíl od simulační úlohy tu hotové optimalizační algoritmy nejsou povolené, obecné knihovny jako numpy ano. Váš kód spustíme na tajných instancích dvakrát: v průběžné kontrole v polovině projektu a ve finále; po obou zveřejníme žebříček. Podrobnosti jsou v pravidlech black-box soutěže.

Vizuální bonusy
Kdo si chce pohrát, může k projektu přidat bonusové úlohy: evoluce autíček, portrét z trojúhelníků, hejno proti predátorovi… Zadání jsou úmyslně otevřená – dostanete data či simulátor, ukázku počátečního stavu a animaci pro inspiraci, zbytek je na vás. Každý bonus je za 2 body nad 30 bodů projektu, tým může získat nejvýš 2 bonusy (4 body).

Zadání je výchozí bod, ne mantinel
Cílem je téma dobře prozkoumat, ne jen odškrtat kroky ze zadání. Pokud během práce zjistíte, že by bylo dobré zadání trochu upravit, vylepšit nebo rozšířit (jiný požadavek, realističtější data, další experiment, lepší metoda ověření), klidně to udělejte. Stačí změnu u obhajoby uvést a zdůvodnit (a krátce ji popsat v README úlohy).

Jak to probíhá
Tým a výběr úloh. Utvořte tým nejvýš tří lidí (klidně i dva nebo sami) a přihlaste se v e-learningu: členové týmu a vybrané úlohy (jedna M a jedna S). Každou úlohu řeší nejvýš jeden tým. Registrace se spouští v úterý 10. 11. 2026 ve 20:00.
Repozitář. Založte si repozitář na GitHubu podle šablony repozitáře (zip) (složky model-uloha/, simulacni-uloha/, blackbox/); jak ji zprovoznit, popisuje její README.md. Repozitář může být soukromý; nasdílejte ho účtu tomasvicar (Settings → Collaborators → Add people).
Práce. Zadání, data a u simulační úlohy i simulátor najdete v detailu úlohy. Zadání popisuje problém a nový požadavek, ne postup: model, jeho parametry, řešení i kontroly navrhnete a zdůvodníte sami. Šablona repozitáře dává jen kostru (složky, reseni.py, ukázkové testy, spuštění jedním příkazem), obsah je na vás.
Obhajoba. Obhajuje celý tým společně: krátkou prezentací představíte, co jste řešili a jak, a pak odpovídáte na otázky. Ptát se můžeme kohokoli na kteroukoli část.
Termíny
Zadání projektu a spuštění registrace v e-learningu	út 10. 11. 2026, 20:00
Uzávěrka registrace (týmy, úlohy M a S)	út 24. 11. 2026, 20:00
Black box: uzávěrka průběžné kontroly	út 24. 11. 2026, 20:00
Finální odevzdání (repozitář, black box – finále)	út 8. 12. 2026, 23:59
Obhajoby (všechny týmy, pořadí není stanovené; přijďte včas)	st 9. 12. 2026 od 14:00, SD1.49
Hodnocení (30 bodů)
Část	Body
Modelová úloha (M)	6
Simulační úloha (S)	6
Black-box soutěž (finále podle pořadí; první tři týmy průběžné kontroly +2, celkem nejvýš 6)	6
Reprodukovatelnost, implementace a dokumentace	4
Obhajoba	8
Vizuální bonusy (nad 30 bodů)	2 za bonus, nejvýš 2 bonusy
Reprodukovatelnost: celý projekt se spustí jedním příkazem na čistém stroji, prostředí je zamčené (uv.lock), čísla ve zprávě odpovídají běhu.
Implementace: čitelně oddělená data → model → řešení → kontrola, vlastní kontroly přípustnosti a aspoň jeden test, který odhalí chybné řešení.
Dokumentace: README se spuštěním a u každé úlohy stručný popis modelu, výsledků a jejich interpretace.
Obhajoba: tým obhajuje společně, ale každý musí rozumět všemu, i částem, které psal někdo jiný. Cílem je hezky a co nejzajímavěji vysvětlit problémy, které jste řešili, jak jste je vyřešili a jak jste řešení vylepšovali – u obou úloh i u metody pro black box. Bonusy stačí ukázat animací na jednom slidu.
Umělá inteligence
Používat AI je povolené (a očekáváme, že budete používat i AI agenty, např. Claude Code, Codex nebo GitHub Copilot v režimu agenta). V README uveďte, s čím vám pomohla a jak jste její výstupy ověřili. Body ale dostanete za porozumění: u obhajoby budete vysvětlovat model a odpovídat na otázky typu „co kdyby“: jak byste model upravili, kdyby se zadání trochu změnilo (jiný rozpočet, další omezení, jiná data).