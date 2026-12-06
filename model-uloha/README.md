# M03 – Zaostrite snímku jadier: záporné fotóny neexistujú

Spustenie z koreňa repozitára:

```
uv sync
uv run python model-uloha/reseni.py               # všetky výstupy do model-uloha/vystupy/
uv run python model-uloha/reseni.py --prepocitat  # aj uložené riešenia CVXPY znova
uv run python model-uloha/m03/doplnky.py          # len kroky 10 až 12 (bez CVXPY, asi 7 min)
uv run pytest model-uloha
```

Riešenia CVXPY sa ukladajú do `vystupy/cache/`, ktorý v repozitári nie je. Prvý beh na čistom stroji ich preto počíta (kroky 1 až 9 asi 25 min), ďalšie behy ich načítajú (asi 50 s). Kroky 10 až 12 sa počítajú vždy a trvajú asi 7 min.

Verzie knižníc, časy krokov a hlavné čísla z posledného behu sú vo [`vystupy/suhrn.md`](vystupy/suhrn.md).

| cesta | obsah |
|---|---|
| `data/` | obsah `data-M03.zip` |
| `m03/data.py` | načítanie; model dostane len merania (y, b, σ), pravda je oddelene |
| `m03/model.py` | PSF, matice H a D, dopredný model, χ² rezíduí |
| `m03/tichonov.py` | Tichonov, orez, hodnota cieľa |
| `m03/nezaporny.py` | nezáporný model v CVXPY, cache riešení |
| `m03/metriky.py` | metriky proti pravde, orákulové λ |
| `m03/kontroly.py` | KKT, duálna medzera, riešenie cez `lsq_linear` |
| `m03/volba_lambda.py` | diskrepancia, L-krivka, GCV |
| `m03/pozadie.py` | experiment s pozadím, pozadie ako neznáma |
| `m03/aktivna_mnozina.py` | vlastný riešič nezáporného modelu bez CVXPY (aktívna množina) |
| `m03/richardson_lucy.py` | Richardsonova–Lucyho iterácia |
| `m03/doplnky.py` | kroky 10 až 12: RL, iné podmienky, robustnosť voľby λ |
| `docs/` | pracovné podklady v angličtine (rozbor zadania) |
| `reseni.py` | prepočíta všetky výstupy |
| `tests/` | testy |
| `vystupy/` | grafy a tabuľky, v `vystupy/cache/` uložené riešenia CVXPY |

## Model

Neznámou je ostrý obraz $x \in \mathbb{R}^{48\times48}$ vo fotónoch na pixel, vektorizovaný po riadkoch ($n = 2304$). Meranie $y \in \mathbb{R}^{64\times64}$ ($m = 4096$) sa modeluje ako $y \sim \text{Poisson}(Hx + b)$ so známym pozadím $b = 20$.

$H$ je plná 2D konvolúcia s gaussovskou PSF (σ = 2,5, jadro 17 × 17, $r = \lceil 3\sigma\rceil = 8$, súčet 1), takže $x_{pq}$ leží pod $y_{p+8,q+8}$ a súčet stĺpcov je 1 (fotóny sa zachovávajú). $D$ sú prvé diferencie medzi susednými pixelmi vnútri výrezu, vertikálne aj horizontálne ($4512$ riadkov); konštantný obraz netrestá. Na pravde dáva model χ²/pixel = 1,028 pri očakávanej hodnote $1 \pm 0{,}022$, model posunutý o pixel 1,338 ([`krok2_model.md`](vystupy/krok2_model.md)). Singulárne čísla $H$ idú od 0,98 po 2,4·10⁻⁸, podmienenosť je 4·10⁷, takže bez regularizácie sa šum zosilní o niekoľko rádov.

Základný model je Tichonovova dekonvolúcia bez obmedzení:

$$
\min_{x}\  f_\lambda(x) = \Vert Hx - (y-b)\Vert_2^2 + \lambda\ \Vert Dx\Vert_2^2 .
$$

Cieľ je kvadratický s Hessiánom $2(H^\top H + \lambda D^\top D)$, ktorý je kladne definitný, lebo $H$ má plnú stĺpcovú hodnosť. Úloha je teda konvexná s jediným minimom, ktoré spĺňa normálne rovnice $(H^\top H + \lambda D^\top D)\hat x_\lambda = H^\top (y - b)$. Riešia sa Choleskyho rozkladom. Orez zo cvičenia je $\max(\hat x_\lambda, 0)$ po zložkách, teda úprava po výpočte, nie riešenie nejakej úlohy.

Upravený model má ten istý cieľ a obmedzenie $x \ge 0$. Cieľ je konvexný a množina $\lbrace x \ge 0\rbrace$ je prienik polpriestorov, teda konvexná, takže ide o konvexný kvadratický program s jediným optimom. Optimum charakterizujú KKT podmienky

$$
\nabla f_\lambda(\hat x) = \mu,\quad \hat x \ge 0,\quad \mu \ge 0,\quad \mu_i \hat x_i = 0,
$$

čiže na pixeloch s $\hat x_i > 0$ je gradient nulový a na pixeloch s $\hat x_i = 0$ nezáporný.

Keďže cieľ je kvadratický s minimom $\hat x_T$ (Tichonov) a $Q = H^\top H + \lambda D^\top D$, pre každé $x$ platí $f_\lambda(x) = f_\lambda(\hat x_T) + (x - \hat x_T)^\top Q\,(x - \hat x_T)$. Nezáporné optimum je teda projekcia Tichonovovho riešenia na množinu $\{x \ge 0\}$ v norme danej maticou $Q$, kým orez je projekcia v obyčajnej euklidovskej norme. Z toho hneď plynie $f(\text{Tichonov}) \le f(\text{nezáporný}) \le f(\text{orez})$ a aj to, prečo orez optimom nie je: $Q$ viaže susedné pixely, takže po vynulovaní záporného pixelu sa majú zmeniť aj jeho susedia.
 Riešime ho v CVXPY so solverom Clarabel, λ je `cp.Parameter`, aby sa problém zostavil iba raz. Jedno riešenie trvá asi 22 s, preto sa 33 hodnôt λ od 10⁻⁴ do 1 ukladá do `vystupy/cache/`.

Hlavnou metrikou je priemerná absolútna relatívna chyba integrovaného jasu 19 jadier (súčet $x$ cez masku jadra), lebo jas jadra je úmerný množstvu DNA a práve ten laboratórium zapisuje. Okrem nej sa sleduje maximálna chyba a bias jasu, RMSE celého obrazu, v jadrách a na pozadí a súčet $x$ na pozadí (v pravde 76 fotónov), ktorý ukazuje falošný jas. Pravdu používa iba vyhodnotenie. Pre každú metriku sa ako referencia hľadá aj λ najlepšie podľa pravdy (orákulum).

## Výsledky

![Tichonov a orez](vystupy/krok3_obrazy.png)

Tichonov pri λ = 4,2·10⁻³ (najlepšie RMSE) má 807 záporných pixelov z 2 304 so zápornou hmotou 7 773 fotónov. 97 % tejto hmoty je na pozadí a 79 % v páse 1 až 3 px okolo jadier, v maskách jadier len 3 % ([`krok3_tichonov.md`](vystupy/krok3_tichonov.md)). Orez pridá do obrazu práve týchto 7 773 fotónov, súčet stúpne zo 44 729 na 52 502 (pravda 44 948).

Porovnanie pri najlepšom λ každého modelu podľa chyby jasu ([`krok6_porovnanie.md`](vystupy/krok6_porovnanie.md)):

| model | λ | RMSE | RMSE pozadia | Σx na pozadí | chyba jasu | max. chyba | bias |
|---|---|---|---|---|---|---|---|
| Tichonov | 2,4·10⁻² | 22,8 | 8,6 | −830 | 6,5 % | 25,0 % | −0,8 % |
| orez | 2,4·10⁻² | 22,3 | 6,3 | 4 119 | 6,5 % | 25,0 % | −0,8 % |
| nezáporný | 5,6·10⁻³ | 16,7 | 2,6 | 788 | 4,3 % | 20,0 % | −1,8 % |

![Porovnanie obrazov](vystupy/krok6_obrazy.png)
![Jasy jadier](vystupy/krok6_jasy_jadier.png)

Nezáporný model je presnejší v 14 z 19 jadier. Najlepšie dosiahnuté RMSE je 20,7 (Tichonov), 19,3 (orez) a 15,2 (nezáporný).

![Cena v cieli](vystupy/krok6_cena_v_cieli.png)

Pri rovnakom λ platí $f(\text{Tichonov}) \le f(\text{nezáporný}) \le f(\text{orez})$. Nezápornosť zvýši pôvodný cieľ o 1,0 až 3,1 % (pri najlepšom λ o 2,3 %), orez o 1,1 až 546 % ([`krok6_cena_v_cieli.csv`](vystupy/krok6_cena_v_cieli.csv)).

| metrika | najlepšie λ, Tichonov | najlepšie λ, nezáporný | pomer |
|---|---|---|---|
| RMSE | 4,2·10⁻³ | 1,8·10⁻³ | 2,4 |
| RMSE pozadia | 3,2·10⁻² | 4,2·10⁻³ | 7,5 |
| chyba jasu | 2,4·10⁻² | 5,6·10⁻³ | 4,2 |

![Metriky v závislosti od λ](vystupy/krok5_metriky_vs_lambda.png)

Chyba jasu ostáva do 1,25-násobku svojho minima v rozsahu 0,6 dekády λ pri Tichonovovi a 1,6 dekády pri nezápornom modeli ([`krok5_nezaporny.md`](vystupy/krok5_nezaporny.md)).

## Interpretácia

Požiadavka $x \ge 0$ stojí v pôvodnom cieli 1 až 3 %. To je menej, než o koľko kolíše samotná energia šumu (smerodajná odchýlka asi 3 100 pri fite okolo 130 000), takže fyzikálne prípustný obraz vysvetľuje dáta prakticky rovnako dobre. Orez je pri malom λ v cieli horší až 6,5-krát.

Prínos je hlavne na pozadí a v jase jadier. RMSE pozadia klesne z 8,6 na 2,6 a falošný jas je 788 fotónov oproti 4 119 pri oreze. Asi 60 % pixelov riešenia je presne nulových, v pravde je to 64 %. Chyba jasu klesne zo 6,5 % na 4,3 % a najhoršie jadro z 25 % na 20 %.

Orez jasu jadier nepomôže, lebo záporné hodnoty ležia mimo masiek. Zmaže zápornú časť zákmitov okolo jadier, kladnú nechá, takže pozadiu pridá fotóny a jas v maskách sa nezmení. Nezáporný model zákmity vôbec nevytvorí a fotóny, ktoré by Tichonov rozložil do zákmitov, umiestni tam, kde ich dáta vysvetlia najlepšie, teda do jadier.

Úzke optimum Tichonova pre jas je v skutočnosti miesto, kde sa vyrušia dve chyby. Pri malom λ jas jadier nadhodnocuje (bias +6,7 % pri λ = 10⁻³, kladný náprotivok záporných zákmitov okolo jadier), pri veľkom ho rozmazanie podhodnocuje (−12,4 % pri λ = 10⁻¹) a minimum chyby leží tam, kde bias mení znamienko (−0,8 % pri λ = 2,4·10⁻²). Nezáporný model zákmity nemá, jeho bias je pri malom λ stále okolo −2 % ([`krok4_metriky_sweep.csv`](vystupy/krok4_metriky_sweep.csv), [`krok5_nezaporny_sweep.csv`](vystupy/krok5_nezaporny_sweep.csv)).

Nezápornosť zmenší najlepšie λ dva- až štvornásobne (pre pozadie 7,5-krát). Obmedzenie samo potláča šum na pozadí, kde je pravda nulová, a hladkostný trest môže byť slabší, takže jadrá ostanú ostrejšie. Rozsah λ s dobrou chybou jasu je pritom asi desaťkrát širší.

## Kontroly

Optimalita nezáporného modelu je kontrolovaná kódom nezávislým od CVXPY ([`krok7_kontrola_optimality.md`](vystupy/krok7_kontrola_optimality.md)). Hodnota cieľa prepočítaná v numpy sa so solverom zhoduje na všetkých 33 λ. KKT podmienky (relatívne k mierke gradientu) sú splnené: prípustnosť presne, komplementarita do 8·10⁻⁹, projektovaný gradient do 1,7·10⁻⁴. Ako certifikát slúži duálna medzera: z $\mu = \max(\nabla f(\hat x), 0)$ vychádza Lagrangeova dolná hranica $q(\mu) \le p^{\ast}$, takže $f(\hat x) - p^{\ast} \le f(\hat x) - q(\mu)$. Pre Clarabel je relatívna medzera do 10⁻⁸. Pri piatich λ je úloha vyriešená aj OSQP (iná metóda, ADMM) a `scipy.optimize.lsq_linear` mimo CVXPY ako $\min\Vert[H;\sqrt\lambda D]x - [y-b;0]\Vert^2$ s $x\ge0$. Ciele sa zhodujú na 8 až 9 platných cifier.

Orezané riešenie optimom nie je. Je prípustné, ale stacionaritu porušuje až o 41 % mierky gradientu, cieľ má o 0,1 až 526 % vyšší a relatívna duálna medzera je 0,05 až 3,1.

![Kontrola optimality](vystupy/krok7_kontrola_optimality.png)

V testoch (`tests/test_pokazene_riesenia.py`) je referenčné optimum a deväť jeho pokazených verzií: orez, Tichonov bez obmedzenia, posun o pixel, transpozícia, pridaný šum, jeden záporný pixel, riešenie pre iné λ, riešenie pre zlé pozadie a násobok 1,05. Žiadna z nich kontrolou KKT neprejde. `tests/test_integracia.py` takto overuje aj všetkých 38 uložených riešení.

## Voľba λ bez pravdy

Porovnané sú tri pravidlá, ktoré používajú len $y$, $b$, $H$ a $D$ ([`krok8_volba_lambda.md`](vystupy/krok8_volba_lambda.md)). Princíp diskrepancie volí λ tak, aby $\Vert H\hat x_\lambda - (y-b)\Vert^2 = \sum y$, lebo pri Poissonovom šume je rozptyl rovný strednej hodnote. Fit rastie s λ, takže pre nezáporný model stačí bisekcia so siedmimi riešeniami. L-krivka hľadá bod najväčšej krivosti krivky $(\log\text{fit}, \log\Vert Dx\Vert^2)$. GCV minimalizuje $m\ \Vert r_\lambda\Vert^2 / (m - \mathrm{tr} A_\lambda)^2$, kde $\mathrm{tr}A_\lambda$ je efektívny počet parametrov; pri Tichonovovi $A_\lambda = H(H^\top H+\lambda D^\top D)^{-1}H^\top$, pri nezápornom modeli sa stopa počíta len cez nenulové pixely, kde je riešenie lokálne lineárne v dátach.

| model | pravidlo | λ | chyba jasu | strata jasu | RMSE | strata RMSE |
|---|---|---|---|---|---|---|
| Tichonov | orákulum (jas) | 2,4·10⁻² | 6,5 % | 0 | 22,8 | +10 % |
| Tichonov | GCV | 5,6·10⁻³ | 9,7 % | +49 % | 20,7 | +0 % |
| Tichonov | diskrepancia | 6,5·10⁻³ | 9,5 % | +46 % | 20,8 | +1 % |
| Tichonov | L-krivka | 7,5·10⁻² | 10,0 % | +53 % | 25,5 | +23 % |
| nezáporný | orákulum (jas) | 5,6·10⁻³ | 4,3 % | 0 | 16,7 | +10 % |
| nezáporný | GCV | 1,0·10⁻³ | 4,4 % | +4 % | 15,5 | +2 % |
| nezáporný | diskrepancia | 7,6·10⁻⁴ | 4,6 % | +7 % | 16,0 | +5 % |
| nezáporný | L-krivka | 7,5·10⁻² | 12,1 % | +182 % | 24,4 | +61 % |

Jedna inštancia nestačí, preto sú pravidlá vyskúšané aj na nových realizáciách Poissonovho šumu z tej istej pravdy (10 pre Tichonov, 6 pre nezáporný model). Strata jasu oproti orákulu, medián a maximum:

| model | GCV | diskrepancia | L-krivka |
|---|---|---|---|
| Tichonov | +43 % / +112 % | +8 % / +77 % | +56 % / +105 % |
| nezáporný | +24 % / +46 % | +54 % / +97 % | +69 % / +112 % |

![Robustnosť voľby λ](vystupy/krok8_robustnost.png)

V tomto menšom pokuse vychádza pre nezáporný model najlepšie GCV (na 20 realizáciách nižšie ho dopĺňam poistkou). Je najstabilnejšie, nepotrebuje odhad šumu a menšie λ, ku ktorému mierne ťahá, tu takmer neškodí, lebo chyba jasu nezáporného modelu je v λ plochá. Na nových realizáciách má mediánovú chybu jasu 5,0 % (orákulum 4,5 %), čo je stále menej ako Tichonov s orákulom (6,3 %). Pre Tichonov je GCV dobré, ak ide o obraz (medián straty RMSE 2 %), pre jas jadier dobré pravidlo nemá, lebo najlepšie λ pre jas a pre RMSE sa líšia asi šesťkrát. Diskrepancia je nestabilná, lebo energia šumu sama kolíše o 2,5 % a fit sa pri malom λ mení pomaly, takže odchýlka šumu o jednu smerodajnú odchýlku posunie λ až o dekádu. L-krivka tu nemá ostrý roh a vždy volí príliš veľké λ.

### Robustnosť na 20 realizáciách a poistka pre GCV

Šesť až desať realizácií je málo, preto krok 12 opakuje porovnanie na 20 realizáciách s vlastným riešičom (aktívna množina, jedno λ za desatiny sekundy, KKT skontrolované pri každom riešení; mriežka 19 hodnôt λ). Strata jasu oproti orákulu ([`krok12_robustnost.md`](vystupy/krok12_robustnost.md)):

| model | pravidlo | medián λ | medián chyby jasu | strata jasu, medián / max | strata RMSE, medián / max |
|---|---|---|---|---|---|
| Tichonov | diskrepancia | 3,2·10⁻² | 7,0 % | +7 % / +59 % | +10 % / +16 % |
| Tichonov | GCV × diskrepancia | 1,0·10⁻² | 6,8 % | +9 % / +44 % | +1 % / +5 % |
| Tichonov | GCV | 3,2·10⁻³ | 8,5 % | +36 % / +105 % | +2 % / +16 % |
| Tichonov | L-krivka | 5,6·10⁻² | 9,0 % | +41 % / +66 % | +15 % / +19 % |
| nezáporný | GCV × diskrepancia | 3,2·10⁻³ | 4,9 % | +3 % / +16 % | +2 % / +22 % |
| nezáporný | GCV | 7,8·10⁻⁴ | 5,1 % | +14 % / +84 % | +16 % / +170 % |
| nezáporný | diskrepancia | 1,8·10⁻² | 6,2 % | +34 % / +125 % | +18 % / +40 % |
| nezáporný | L-krivka | 5,6·10⁻² | 10,7 % | +132 % / +194 % | +37 % / +46 % |

![Robustnosť pravidiel na 20 realizáciách](vystupy/krok12_robustnost.png)

Poradie pravidiel z menšieho pokusu sa potvrdilo, ale dve veci vidno až tu. Po prvé, hlavná inštancia je mierne netypická realizácia šumu: energia šumu $\|y - H x_{\text{pravda}} - b\|^2$ je 131 367 pri očakávaní 126 868 so smerodajnou odchýlkou asi 3 100, teda o 1,4 smerodajnej odchýlky vyššia (χ²/pixel = 1,028, [`krok2_model.md`](vystupy/krok2_model.md)). Diskrepancia preto na nej volí pre nezáporný model malé λ a vyzerá dobre (+7 %), na typickom šume však volí λ asi päťkrát väčšie, než treba (medián +34 %). Po druhé, GCV pri nezápornom modeli kolíše v λ o viac než dekádu a v najhoršom prípade stratí 84 % v jase a 170 % v RMSE, vždy smerom k príliš malému λ.

GCV a diskrepancia sa mýlia opačným smerom, preto som skúsil ich geometrický priemer $\lambda = \sqrt{\lambda_{\text{GCV}}\,\lambda_{\text{disk}}}$. Pre nezáporný model stráca v mediáne 3 % a najviac 16 %, čo je rovnaké maximum, aké má jedno pevné λ zvolené podľa pravdy. **Ako pravidlo bez pravdy pre nezáporný model preto navrhujem tento priemer**; samotné GCV ostáva použiteľné, ak ide len o jas. Treba k tomu povedať dve výhrady: priemer je heuristika bez teoretického zdôvodnenia a navrhol som ho až po tom, čo som na týchto realizáciách videl opačné chyby oboch pravidiel, takže jeho výsledok je mierne optimistický a patrilo by sa ho overiť na inom výreze snímky.

Najlepšie λ sa medzi realizáciami mení málo (rozptyl 0,16 až 0,26 dekády) a jedno pevné λ pre všetkých 20 realizácií stráca najviac 16 %. Pre tisíc snímok z toho istého mikroskopu by teda stačilo λ nastaviť raz na simulácii so známym σ, $b$ a Poissonovým šumom. Najlepšie λ však závisí od expozície a pozadia (krok 11), takže kalibrácia platí len pre dané podmienky snímania.

## Vlastný experiment

**Otázka: ako sa zmení jas jadier, keď je pozadie odhadnuté o 5 alebo 10 % vedľa ($\hat b$ = 18, 19, 21, 22), je nezáporný model citlivejší ako Tichonov a pomôže, keď bude pozadie neznámou?**

Dáta aj λ (najlepšie pre jas) sú pevné, mení sa len odčítané $\hat b$ ([`krok9_pozadie.md`](vystupy/krok9_pozadie.md)).

| chyba jasu / bias | b̂ = 18 | 19 | 20 | 21 | 22 |
|---|---|---|---|---|---|
| Tichonov | 10,2 % / +8,3 % | 8,2 % / +3,8 % | 6,5 % / −0,8 % | 7,5 % / −5,3 % | 10,1 % / −9,9 % |
| nezáporný | 9,3 % / +9,0 % | 6,4 % / +3,8 % | 4,3 % / −1,8 % | 8,1 % / −8,1 % | 14,7 % / −14,7 % |

| pozadie ako neznáma | odhad b | chyba jasu | bias |
|---|---|---|---|
| Tichonov | 20,34 | 6,6 % | −2,3 % |
| nezáporný | 19,74 | 4,8 % | −0,3 % |

![Experiment s pozadím](vystupy/krok9_pozadie.png)

Chyba pozadia o 1 fotón/px je 4 096 fotónov v celom meraní, čo je 9 % signálu jadier. Chyba 10 % preto posunie jas jadier o 9 až 15 %, viac než celá chyba modelu. Tichonov je v dátach lineárny, $\hat x(\hat b) = \hat x(b) - (\hat b - b)\ u$ s $u = (H^\top H+\lambda D^\top D)^{-1}H^\top\mathbf 1$, a predpovedaná zmena biasu ±9,07 % sedí s výpočtom presne. Nezáporný model je citlivejší a nesymetrický (+10,8 % a −12,9 %): pri nadhodnotenom pozadí nemôže chýbajúce fotóny pokryť zápornými hodnotami na pozadí, a tak ich berie z jadier. Keď je $b \ge 0$ ďalšia premenná, cieľ ostáva konvexný kvadratický. Pozadie sa dá odhadnúť vďaka okrajom plnej konvolúcie a nulám v $x$; nezáporný model ho odhadne na 19,74 s chybou jasu 4,8 % (so známym pozadím 4,3 %).

### Richardsonova–Lucyho iterácia

Otázka: kam sa medzi oba modely zaradí klasický algoritmus mikroskopie a dá sa jeho počet iterácií zvoliť bez pravdy? RL maximalizuje Poissonovu vierohodnosť (konvexná úloha), nezápornosť zachováva sama a regularizáciou je počet iterácií ([`krok10_rl.md`](vystupy/krok10_rl.md)).

| metóda | parameter | chyba jasu | bias | RMSE | RMSE pozadia |
|---|---|---|---|---|---|
| Tichonov, najlepšie λ pre jas | λ = 2,4·10⁻² | 6,5 % | −0,8 % | 22,8 | 8,6 |
| nezáporný, najlepšie λ pre jas | λ = 5,6·10⁻³ | 4,3 % | −1,8 % | 16,7 | 2,6 |
| RL, najlepší počet iterácií pre jas | 155 | 5,3 % | −3,4 % | 17,8 | 2,7 |
| RL, zastavenie pri χ²/pixel ≤ 1 | 195 | 5,3 % | −3,2 % | 17,9 | 2,7 |
| RL bez zastavenia | 3 000 | 7,3 % | −3,7 % | 41,8 | 6,7 |

![Richardson–Lucy](vystupy/krok10_rl.png)

RL je medzi oboma modelmi: pozadie má rovnako čisté ako nezáporný model, jas jadier o niečo horší. Bez zastavenia zosilňuje šum (RMSE 41,8 po 3 000 iteráciách). Zastavenie pri χ²/pixel ≤ 1 na hlavnej inštancii vyjde takmer presne na optimum, ale na 20 realizáciách (krok 12) zastaví v mediáne už po 50 iteráciách s chybou jasu 9,0 %, o 62 % horšou než pri najlepšom počte iterácií. Je to ten istý jav ako pri diskrepancii: hlavná inštancia má nadpriemerný šum, takže hranicu χ² = 1 dosiahne neskoro. Nezáporný model s pravidlom bez pravdy (medián 4,9 %) je teda porovnateľný s RL pri najlepšom počte iterácií (medián 5,0 %) a výrazne lepší než RL so zastavením bez pravdy.

### Kedy nezápornosť pomáha menej

Otázka: ako prínos závisí od pozadia, šírky PSF a počtu fotónov? Z pravdy som simuloval 5 meraní na podmienku a oba modely dostali svoje najlepšie λ, aby sa porovnával model, nie voľba parametra ([`krok11_podmienky.md`](vystupy/krok11_podmienky.md)). Prínos je medián pomeru chýb Tichonov / nezáporný.

| podmienka | jas: Tichonov | jas: nezáporný | prínos v jase | nezáporný lepší | prínos v RMSE |
|---|---|---|---|---|---|
| zadanie (σ = 2,5, b = 20) | 6,4 % | 4,6 % | 1,51× | 5 z 5 | 1,25× |
| b = 0 | 5,4 % | 3,0 % | 1,78× | 5 z 5 | 1,23× |
| b = 100 | 8,9 % | 7,1 % | 1,26× | 4 z 5 | 1,23× |
| b = 500 | 14,1 % | 16,0 % | 0,97× | 1 z 5 | 1,16× |
| σ = 1,5 | 4,2 % | 3,1 % | 1,44× | 5 z 5 | 1,20× |
| σ = 3,5 | 9,0 % | 9,7 % | 0,97× | 2 z 5 | 1,24× |
| expozícia × 0,1 | 31,2 % | 26,3 % | 0,93× | 2 z 5 | 1,05× |
| expozícia × 10 | 4,7 % | 1,2 % | 4,06× | 5 z 5 | 1,35× |

![Prínos nezápornosti pri iných podmienkach](vystupy/krok11_podmienky.png)

Prínos v obraze (RMSE) je stabilný, 1,2- až 1,35-násobný, a stráca sa len pri desaťkrát kratšej expozícii. Prínos v jase jadier závisí od pomeru signálu k šumu pozadia: pri pozadí 500, PSF so σ = 3,5 a desatinovej expozícii zmizne, pri desaťnásobnej expozícii je štvornásobný. Hodnoty tesne pod 1 sú pri piatich realizáciách v rámci šumu, znamenajú „žiadny prínos“, nie škodu. Najlepšie λ sa s podmienkami mení až o dekádu.

## Otázky na zamyslenie

**Kde ležia záporné fotóny a čomu orez pomôže?**

Takmer všetky (97 %) sú na pozadí, väčšina v páse 1 až 3 px okolo jadier. Sú to zákmity lineárneho odhadu pri ostrých hranách jadier na nulovom pozadí, menšia časť je pri okraji výrezu. Orez zlepší vzhľad pozadia, ale len napoly, lebo kladná časť zákmitov ostane. Jas jadier nezlepší, falošný jas na pozadí zvýši z −830 na 4 119 fotónov a optimom nie je. Keby masky jadier zasahovali do pásu zákmitov, orez by jas systematicky nadhodnotil.

**Na čom stojí prínos nezápornosti?**

Na tom, že pravda je riedka (64 % nulových pixelov) a jadrá majú ostré hrany, takže obmedzenie je aktívne na veľkej časti obrazu a dodáva informáciu, ktorú hladkostný trest nemá. Druhý predpoklad je presne známe pozadie. Prínos by bol menší pri hustej snímke s málom pozadia alebo s difúznym signálom medzi jadrami, pri vysokom pozadí, kde šum $\sqrt b$ prekryje signál, pri hladkom objekte alebo užšej PSF (menej zákmitov) a pri zle odhadnutom pozadí, ak sa neodhaduje spolu s $x$ (pri $\hat b = 22$ je nezáporný model horší ako Tichonov).

Na čom stojí prínos nezápornosti? Na tom, že pravda je riedka (64 % nulových pixelov) a jadrá majú ostré hrany, takže obmedzenie je aktívne na veľkej časti obrazu a dodáva informáciu, ktorú hladkostný trest nemá. Druhý predpoklad je presne známe pozadie. Prínos by bol menší pri hustej snímke s málom pozadia alebo s difúznym signálom medzi jadrami, pri vysokom pozadí, kde šum $\sqrt b$ prekryje signál, pri hladkom objekte a pri zle odhadnutom pozadí, ak sa neodhaduje spolu s $x$ (pri $\hat b = 22$ je nezáporný model horší ako Tichonov). Krok 11 to potvrdzuje číslami: v jase jadier prínos zmizne pri pozadí 500, pri širšej PSF (σ = 3,5) a pri desatinovej expozícii, kým pri užšej PSF (σ = 1,5) ostáva.

Normované rezíduá $(y - H\hat x - b)/\sqrt{H\hat x + b}$ majú vyzerať ako šum: χ²/pixel okolo 1 a v mape rezíduí žiadne obrysy jadier (obrysy znamenajú príliš veľké λ, χ² výrazne pod 1 príliš malé). Výsledok sa nemá výrazne meniť pri malej zmene λ ani pri novej realizácii šumu a súčet $\hat x$ má sedieť so $\sum(y-b)$. Pravidlá pre model s obmedzením a bez neho neplatia rovnako. Pri nezápornom modeli je fit v λ ešte plochší, takže diskrepancia je menej stabilná, a GCV je len aproximácia cez nenulové pixely. Najlepšie λ sa medzi modelmi líši dva- až štvornásobne, takže λ z Tichonova sa nedá prebrať.

## Zmeny oproti zadaniu

Model ani vyhodnotenie som nemenil. Maticu $D$ zadanie presne neurčuje; zvolil som prvé diferencie iba medzi pixelmi vnútri výrezu, takže trest nepočíta skok na okraji a netrestá jadrá, ktoré sa okraja dotýkajú. Nezáporný model počítam na 33 hodnotách λ od 10⁻⁴ do 1 namiesto celej mriežky Tichonova (57 hodnôt od 10⁻⁵ do 10²), lebo jedno riešenie trvá asi 22 s a mimo tohto rozsahu je výsledok buď zašumený, alebo úplne rozmazaný. Robustnosť voľby λ pre nezáporný model som kvôli času počítal na 6 realizáciách, hrubej mriežke 13 λ a so solverom OSQP, ktorého presnosť je overená v kontrolách (relatívna duálna medzera do 3·10⁻¹²). $H$ a $D$ sú riedke matice, ale $H^\top H$ a $D^\top D$ (2 304 × 2 304) držím plné, lebo Choleskyho rozklad je pri tejto veľkosti rýchly. Navyše som skúsil pozadie ako neznámu z námetov na rozšírenie. Kroky 10 až 12 potrebujú stovky riešení nezáporného modelu, preto ich namiesto CVXPY rieši vlastná primárno-duálna aktívna množina (`m03/aktivna_mnozina.py`); každé jej riešenie prechádza kontrolou KKT a na hlavnej inštancii dáva rovnaké najlepšie λ a chyby ako Clarabel (tabuľka pri RL).

## Testy

`uv run pytest model-uloha` spustí testy v `tests/`: dáta, dopredný model (zhoda s `convolve2d`, zachovanie fotónov, χ² na pravde), Tichonov, metriky, nezáporný model, kontroly optimality, voľba λ (pravidlá nedostanú pravdu), pozadie, vlastný riešič (KKT, zhoda s `lsq_linear`) a RL (nezápornosť, rast vierohodnosti). Zámerne pokazené riešenia sú v `tests/test_pokazene_riesenia.py` a `tests/test_aktivna_mnozina.py`; okrem pokazených optim tam pokazený dopredný model musí zvýšiť χ². Integračné testy nad `vystupy/cache/` sa bez cache preskočia.

## Použitie AI

Rozbor zadania, plán, kód, testy a text tohto README vznikli s agentom Claude Code. Overenie: všetky čísla generuje `reseni.py`; optimalitu nezáporného modelu potvrdzujú KKT podmienky, duálna medzera a tri nezávislé riešiče (Clarabel, OSQP, `lsq_linear`), k tomu vlastná aktívna množina, ktorá s CVXPY nezdieľa žiadny kód a dáva rovnaké výsledky; hlavné čísla (χ² na pravde, podmienenosť, najlepšie RMSE a chyby jasu) som si dal prepočítať samostatným skriptom mimo repozitára. Pracovné podklady v angličtine sú v `docs/`.
