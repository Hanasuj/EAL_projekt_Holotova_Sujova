M03 – Zaostřete snímek jader: záporné fotony neexistují

Modelová úloha M03 · řešení patří do složky model-uloha/ vašeho repozitáře · data: data-M03.zip



Laboratoř měří jas jader obarvených na DNA, aby poznala buňky v mitóze (dělící se buňky mají DNA zhuštěnou, a proto jasnější a menší jádro). Mikroskop ale každý bod obrazu rozmaže, takže sousední jádra splývají a jejich jas se „přelévá“ jedno do druhého. Klasická dekonvoluce obraz zaostří, jenže ve výsledku se mohou objevit záporné hodnoty jasu. Záporné fotony neexistují.



Nabízí se záporné hodnoty prostě oříznout na nulu. Tady jde o víc: co udělá požadavek „jas je nezáporný“ s celým výsledkem, čím se liší od dodatečného ořezu – a jak nastavit regularizaci, když pravý obraz v praxi nikdo nezná.



Pravý obraz je výřez skutečného snímku jader, rozmazání a šum jsou simulované. Díky tomu znáte pravdu a můžete výsledek ověřit.



Co potřebujete vědět z mikroskopie

Fotony a pixely. Kamera počítá fotony, které dopadnou na každý pixel. Ostrý obraz 𝐱 (to, co bychom viděli dokonalým objektivem) je mřížka 48 ×48 pixelů; v každém je počet fotonů, které vyzářilo barvivo v daném místě. Mimo jádra je barviva málo, takže velká část ostrého obrazu je přesně nula.



Rozmazání (PSF). Objektiv neumí zobrazit bod jako bod. Fotony z jednoho místa dopadnou na kameru do malé „skvrny“, které se říká point spread function (PSF). Zde je to gaussovský zvon se směrodatnou odchylkou 𝜎 pixelů, useknutý na čtverec (2⁢𝑟 +1) ×(2⁢𝑟 +1) s 𝑟 =⌈3⁢𝜎⌉ a normovaný na součet 1: fotony se jen přesouvají do sousedních pixelů, žádný se neztratí. Rozmazání je lineární – každý pixel ostrého obrazu přispěje do měření svou skvrnou a skvrny se sčítají (2D konvoluce). Proto kamera vidí o okraj 𝑟 víc než rekonstruovaná oblast: při 𝜎 =2,5 px je 𝑟 =8 px a měřený obraz má 64 ×64 pixelů.



Pozadí a šum. Kamera k rozmazanému obrazu přičte pozadí 𝑏 (offset čipu a slabá autofluorescence, zde stejné ve všech pixelech a přesně známé). Počet fotonů v pixelu je náhodný s Poissonovým rozdělením: jeho rozptyl je roven jeho střední hodnotě, tedy i s pozadím.



Proč nestačí rovnici „vyřešit“. Rozmazání vyhladí jemné detaily skoro na nulu. Přímá inverze je proto musí obrovsky zesílit – a s nimi i šum, který v měření je vždy (obrázek vpravo, červeně). Klasické metody proto inverzi regularizují: výsledek má data proložit a zároveň být „rozumně hladký“. Kolik hladkosti, určuje parametr – a s ním se nastavuje, jestli zbude šum, nebo se jádra rozplizí.



Na čem biologům záleží. Integrovaný jas jádra (součet fotonů přes jádro) je úměrný množství DNA. Chyba v jasu jader je proto důležitější než hezký obrázek.



Vlevo PSF, obraz jednoho svítícího bodu. Uprostřed 1D řez: dvě blízká jádra po rozmazání splynou a měření je zašuměné. Vpravo: přímá inverze zesílí šum (červeně), regularizace ho tlumí.

Vlevo PSF, obraz jednoho svítícího bodu. Uprostřed 1D řez: dvě blízká jádra po rozmazání splynou a měření je zašuměné. Vpravo: přímá inverze zesílí šum (červeně), regularizace ho tlumí.

Data

Archiv data-M03.zip (zdroj a licence v README.txt):



soubor	obsah

instance\_0.npz	hlavní instance: měření, pozadí, PSF, pravda a maska jader

human\_mitosis.tif	původní snímek 512 × 512 (CC0) pro vlastní experimenty; postup přípravy instance je v README.txt

teorie-M03.svg	obrázek z tohoto zadání

instance\_0.npz načtete d = np.load("instance\_0.npz"). Obsahuje:



klíč	tvar	jednotka	význam

y	64 × 64	fotony/px	měření včetně pozadí – vstup modelu

bg	skalár	fotony/px	pozadí 𝑏 (20,0) – vstup modelu

sigma	skalár	px	šířka PSF 𝜎 (2,5) – vstup modelu

truth	48 × 48	fotony/px	pravý ostrý obraz – jen pro vyhodnocení

cells	48 × 48	–	maska jader: 0 = pozadí, 1 až 19 = číslo jádra – jen pro vyhodnocení

Pixel truth\[p, q] (a váš odhad x\[p, q]) leží pod pixelem y\[p + r, q + r] měření, kde 𝑟 =⌈3⁢𝜎⌉ =8. Mimo rekonstruovanou oblast nic nesvítí. Dotýkající se jádra mají v masce cells společné číslo a maska je o pixel širší než jádro.



Úkol

Základní úloha

Výchozí bod je Tichonovova dekonvoluce: nejmenší čtverce mezi rozmazaným odhadem a měřením plus trest za nehladkost obrazu, bez dalších omezení. Je to klasika s řešením v uzavřeném tvaru. Prozkoumejte, jak výsledek závisí na regularizačním parametru a kde leží záporné fotony. Pro srovnání si vezměte i „rychlou opravu“ ze třetího cvičení – záporné pixely oříznout na nulu.



Nový požadavek

Vedoucí laboratoře: „Záporné fotony do tabulky jasů jader psát nebudu. Chci rekonstrukci, která je fyzikálně možná už z modelu, ne dodatečně opravená. A až to pustíte na tisíc snímků, pravý obraz mít nebudete – parametr musí jít nastavit jen z naměřených dat.“



Upravte model tak, aby rekonstrukce byla nezáporná a úloha zůstala konvexní, a navrhněte, jak parametr regularizace zvolit bez znalosti pravdy. Upravený model má přes 2 000 proměnných a jedno řešení v CVXPY může trvat desítky sekund; průchod přes hodnoty parametru si proto naplánujte a mezivýsledky ukládejte.



Co má vaše práce ukázat

Základní model, ořez a upravený model na datech a jejich srovnání: co požadavek stál v původním cíli a co přinesl – v obraze, na pozadí i v jasu jader. Měřítka kvality proti pravdě zvolte a zdůvodněte sami.

Zda a jak nezápornost mění nejvhodnější nastavení regularizace.

Nezávislou kontrolu, že řešení upraveného modelu je opravdu optimum (podmínky optimality, přepočet cíle, jiný řešič), a zda je optimem i ořezané řešení.

Vaše pravidlo pro volbu parametru bez pravdy, jeho zdůvodnění a kolik proti volbě podle pravdy ztrácí – u základního i upraveného modelu. Jako výchozí bod se dají dohledat L-křivka nebo princip diskrepance.

Vlastní experiment s jasnou otázkou, tabulkou nebo grafem a závěrem, například: pozadí odhadnuté o 10 % vedle; požadavek, že rekonstrukce zachová celkový počet fotonů; přepálené pixely kamery; srovnání s Richardsonovou–Lucyho iterací, klasickým algoritmem mikroskopie.

Otázky k zamyšlení

Kde přesně leží záporné fotony a co z toho plyne pro to, čemu ořez pomůže a čemu ne?

Na čem stojí přínos nezápornosti? Za jakých podmínek (jiný snímek, jiné pozadí) by byl menší?

Jak poznáte, že je parametr nastavený dobře, když pravdu nemáte? Platí vaše pravidlo stejně pro model s omezením i bez něj?

Co odevzdáváte

Řešení patří do složky model-uloha/ vašeho týmového repozitáře (šablona projektu). Archiv data-M03.zip obsahuje jedinou složku data-M03/; její obsah rozbalte přímo do model-uloha/data/, takže vznikne např. model-uloha/data/README.txt (ne model-uloha/data/data-M03/README.txt).



Kód, který jedním příkazem (uv run python model-uloha/reseni.py) přepočítá všechny výsledky, tabulky a grafy do model-uloha/vystupy/. Jak kód rozdělíte do funkcí a souborů, je na vás.

model-uloha/README.md podle šablony: model (proměnné, cíl, omezení, základní i upravený; proč je konvexní), výsledky, interpretace a kontroly. Uveďte, co jste oproti zadání změnili a proč.

Testy (uv run pytest model-uloha), mezi nimi aspoň jeden, který odhalí záměrně pokažené řešení.

Hodnotí se, co z výsledků vyčtete a jestli to umíte obhájit, ne shoda s nějakým referenčním číslem. U obhajoby počítejte s otázkou „co když“: malou změnou zadání (např. PSF je širší, pozadí není všude stejné, jádro leží přes okraj výřezu), kterou musíte umět promítnout do modelu.



Náměty na rozšíření

Pozadí jako neznámá. Udělejte z 𝑏 další proměnnou modelu (konstantu, případně pomalu se měnící rovinu). Zůstane úloha konvexní a vrátí se přesnost jasu jader?

Poissonův šum poctivě. Nejmenší čtverce předpokládají stejný šum ve všech pixelech, ale jasné pixely šumí víc. Zkuste váhy nebo přímo věrohodnost Poissonova rozdělení – je také konvexní.

Ostré hrany místo hladkosti. Zkuste trest, který dovolí skoky (total variation), i na jiných výřezech human\_mitosis.tif s jinou 𝜎.

