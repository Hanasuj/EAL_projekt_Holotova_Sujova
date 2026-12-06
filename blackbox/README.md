# Black-box súťaž

Riešič spoločnej black-box súťaže. **Vyhodnocuje sa iba `solve.py`**: funkcia
`solve(f, rng_seed)` má nezmenenú signatúru a importuje vlastné pomocné moduly z
tejto zložky priamo (`import metody`, `import strategie`, `from spolocne import …`),
ako to dovoľuje zadanie. Hotové optimalizátory (`scipy.optimize`, `cma`, `optuna` …)
nepoužívame. Riešič používa iba `numpy`, štandardnú knižnicu Pythonu a `omm_blackbox`.

Úplné pravidlá sú na webe projektu (stránka `blackbox.html`). Podrobné odvodenia,
všetky experimenty a priebeh vývoja sú v zložke `docs/`.

| Súbor | Obsah |
|---|---|
| `solve.py` | vstupný bod `solve(f, rng_seed)`; podľa funkcie vyberie stratégiu |
| `strategie2.py` | **aktuálne stratégie (verzia 2)** pre `f2`, `f20` a `f2000`; Newtonova metóda s modelom z konečných diferencií, polynomický model bloku |
| `strategie.py` | stratégie verzie 1 (priebežná kontrola); používajú sa už len pri rozpočte, ktorý na verziu 2 nestačí |
| `metody.py` | vlastné implementácie metód: Nelderova–Meadova metóda, BFGS s konečnými diferenciami, $(1+1)$-ES, CMA-ES, náhodné hľadanie |
| `spolocne.py` | `Vyhodnocovac` (orezanie do hraníc, kontrola rozpočtu), latinská hyperkocka, `Podpriestor` |
| `spust_lokalne.py` | skript zo šablóny: beh na verejných vývojových seedoch 1–5 |
| `testy/` | testy zo šablóny (`test_solve.py`, `test_importy.py`) a vlastné testy (`test_vlastne.py`) |
| `vystupy/` | tabuľky a grafy z experimentov |
| `docs/analyza_zadania.md` | rozbor zadania, kontrolný zoznam pravidiel, riziká |
| `docs/teoria.md` | matematické východiská použitých metód |
| `docs/navrh_strategii.md` | návrh stratégií a jeho zmeny počas vývoja |
| `docs/vyvojovy_denik.md` | vývojový denník, kroky K01–K08 |
| `docs/experimenty.md` | záznam všetkých experimentov vrátane neúspešných |

Skripty experimentov sú v zložke `experimenty_blackbox/` v koreni repozitára.
Sú mimo `blackbox/`, pretože používajú `matplotlib`, ktorý `test_importy.py`
v tejto zložke nepovoľuje. Na vyhodnotenie riešiča nie sú potrebné.

Spúšťanie z koreňa repozitára:

```bash
uv sync
uv run pytest blackbox                                # kontroly (31 testov)
uv run python blackbox/spust_lokalne.py               # všetky funkcie, 3 seedy algoritmu
uv run python blackbox/spust_lokalne.py --funkce f20  # iba jedna funkcia
```

Výsledky na vývojových seedoch nie sú hodnotenie. Súťaž sa vyhodnocuje na tajných inštanciách.

## Stratégia (verzia 2, po priebežnej kontrole)

Všetky tri funkcie majú definičný obor $[-5, 5]^n$. Hodnotí sa medzera
$\Delta = f(\mathbf{x}_{\text{best}}) - f^*$ zaokrúhlená na 0,1 dekády; hodnota pod
$10^{-8}$ sa počíta ako nula a pri zhode rozhoduje, **po koľkých vyhodnoteniach** bola
úroveň prvýkrát dosiahnutá. Z toho vyplýva spoločná zásada: najpravdepodobnejšia cesta
k optimu ide prvá, zvyšok rozpočtu je poistka (ďalšie štarty) – vyhodnotenia po
dosiahnutí optima už poradie nezhoršia.

V priebežnej kontrole sme skončili štvrtí (priemerné poradie `f2` 3,93, `f20` 3,07,
`f2000` 4,87). Verzia 2 vychádza z novej diagnostiky štruktúry funkcií (D10–D13 v
`docs/experimenty.md`). O funkciách usudzujeme iba z ich hodnôt, ako to zadanie žiada.

Spoločné pravidlá: každý bod sa pred vyhodnotením oreže do hraníc, dávka sa skráti na
zvyšok rozpočtu, všetka náhodnosť pochádza z `np.random.default_rng(rng_seed)`,
o priebehu sa rozhoduje iba podľa počtu vyhodnotení, vracia sa `f.best_x`. Chyba
v stratégii nezhodí beh.

### `f2` (rozpočet 300)

Krajina je zvlnené pozadie (24–43 lokálnych miním) a jedna úzka natočená jama; jej dno
je o 3,2 až 5,9 hlbšie než druhé najlepšie minimum.

1. **Prieskum:** 45 bodov latinskej hyperkocky.
2. **Sonda:** z troch najlepších navzájom vzdialených bodov jeden krok Newtonovej metódy.
   Gradient a Hessova matica sú z konečných diferencií (6 vyhodnotení na model v 2D).
   Záporné vlastné čísla nahradíme absolútnou hodnotou a krok obmedzíme na 0,7.
3. **Dokončenie:** najlepší kandidát sa dokončí Newtonovou metódou (medián 25 vyhodnotení
   oproti 62 pri Nelderovej–Meadovej metóde, D13). Kandidáta opustíme, keď jeho konvexný
   model predpovedá minimum horšie než doteraz najlepšia hodnota.
4. **Poistka:** opakovane 20 nových bodov prieskumu a ďalší kandidáti zo všetkých bodov.

### `f20` (rozpočet 4 000)

Hessova matica v optime je plná, vlastné čísla od ≈ 20 do 3 700 – 19 000. V strmých
smeroch je funkcia takmer kvadratická, v plochých má členy 4. stupňa a slabé zvlnenie;
v náhodnom bode je Hessova matica indefinitná (D12).

1. Štart z najlepšieho z 50 bodov latinskej hyperkocky, **400 vyhodnotení obyčajnej BFGS**
   (dostane sa z oblasti, kde je Hessova matica indefinitná).
2. **Hessova matica z konečných diferencií** ($2n + n(n-1)/2 = 230$ vyhodnotení, krok 0,1);
   absolútne hodnoty vlastných čísel s dolnou hranicou $10^{-3}\lambda_{\max}$; jej inverzia
   je štartovacia matica BFGS.
3. Po konvergencii **spresnenie centrálnymi diferenciami** (dopredné diferencie s
   $h = 10^{-7}$ končili na medzere ≈ $10^{-9}$, tesne pod hranicou $10^{-8}$).
4. **Poistka:** ďalšie štarty obyčajnou BFGS.

### `f2000` (rozpočet 20 000)

Diagnostika D10–D11 ukázala, že funkcia je **súčet nezávislých častí**:

- 13 až 20 silných premenných, oddelených od slabých skokom troch rádov v efekte;
- silné premenné tvoria 4 až 7 **blokov po 2–4 premenných**, medzi blokmi je interakcia
  nulová na presnosť výpočtu;
- slabé premenné sú úplne separabilné a každá má tvar
  $\varphi(x) = \alpha e^{\gamma x} + \beta x + c$ (zhoda na ≈ $4 \cdot 10^{-13}$).

Postup:

1. **Skríning** zo stredu: $f(\mathbf{x}_0 \pm h\mathbf{e}_i)$, $h = 2$ (4 001 vyhodnotení).
   Silné premenné = po posledný skok (pomer ≥ 3) v zoradených efektoch.
2. **Slabé premenné uzavretým vzorcom:** jedno vyhodnotenie navyše v $x_0 + 2h$. Z druhých
   diferencií $S_0 = \varphi(h) - 2\varphi(0) + \varphi(-h)$ a
   $S_1 = \varphi(2h) - 2\varphi(h) + \varphi(0)$ vyjde $e^{\gamma h} = S_1/S_0$,
   potom $\alpha$, $\beta$ a minimum $t^* = \ln(-\beta/(\alpha\gamma))/\gamma$.
   Premenná, na ktorú vzorec nesedí, sa preradí medzi silné.
3. **Bloky:** test interakcií všetkých dvojíc silných premenných (78–190 vyhodnotení),
   bloky sú súvislé komponenty grafu interakcií.
4. **Optimalizácia každého bloku zvlášť:** vzorka bodov v bloku a test, či je blok presný
   polynóm 4. stupňa (15/35/70 koeficientov). Ak áno, globálne minimum polynómu nájdeme
   bez ďalších vyhodnotení. Ak nie (kvadratická miska so zvlnením), štartujeme Newtonovu
   metódu z minima kvadratického modelu, ktorý zvlnenie vyhladí.
5. Spoločné doladenie silných premenných a **poistka**: ďalšie štarty v nepolynomických blokoch.

## Experimenty

Rovnaké inštancie a rovnaké `rng_seed` pre obe verzie; medzera podľa pravidla súťaže.
Inštancie 1–5 majú známe $f^*$, pri ostatných je referencia najlepšia známa hodnota
(odhad). Podrobnosti, diagnostiky a neúspešné pokusy sú v `docs/experimenty.md` (E50–E53).

| Funkcia | Behy | Verzia | Podiel behov s nulovou medzerou | Medián medzery | Najhoršia | Medián vyhodnotení do dosiahnutia |
|---|---|---|---:|---:|---:|---:|
| `f2` | inštancie 1–25 × 12 seedov | 1 | 98,3 % | 0 | 5,85 | 247 |
| `f2` | | **2** | 97,7 % | 0 | 5,81 | **81** |
| `f20` | inštancie 1–25 × 6 seedov | 1 | 96,7 % | $1{,}4 \cdot 10^{-10}$ | 21,9 | 1 514 |
| `f20` | | **2** | 96,0 % | $3{,}5 \cdot 10^{-12}$ | 21,9 | **1 124** |
| `f2000` | inštancie 1–25 × 3 seedy | 1 | 0 % | 0,44 | 9,73 | 8 044 |
| `f2000` | | **2** | **100 %** | 0 | $3{,}6 \cdot 10^{-13}$ | **6 664** |

Párové porovnanie podľa pravidla súťaže (lepšia úroveň, pri zhode menej vyhodnotení):
verzia 2 je lepšia v 285 z 300 behov `f2`, v 143 zo 150 behov `f20` a vo všetkých
75 behoch `f2000`. Na ďalších 20 inštanciách `f2000` (26–45, 2 seedy) dosiahla verzia 2
nulovú medzeru vo všetkých 40 behoch. Najdlhší beh trvá 0,8 s (limity 30, 60 a 120 s).

**Neúspešné pokusy:** `f20` – „skoky“ z nájdeného minima s naučenou maticou (87 % úspešnosť,
lokálne minimá delia bariéry 70 až 1 000); Hessova matica hneď v štarte bez úvodnej BFGS
(rýchlejší medián, ale 90 % kvantil 3 140 vyhodnotení); `f2000` – opakované parabolické
kroky na slabých premenných (po piatich kolách ešte medzera $5 \cdot 10^{-6}$) a Newtonova
metóda na polynomických blokoch (pomalá konvergencia pri singulárnej Hessovej matici).

**Kde riešič zlyháva:**

- `f2`: ≈ 2 % behov nenájde globálnu jamu ani poistkou (medzera 3 až 6). Menší prieskum
  je rýchlejší, ale v ≈ 10 % behov nájde optimum až poistkou (okolo 180. vyhodnotenia).
- `f20`: ≈ 4 % behov skončí v lokálnom minime s medzerou ≈ 15 až 25; na „ťažkých“
  inštanciách (napr. 25) je to častejšie.
- `f2000`: stratégia sa opiera o zistenú štruktúru (separabilné slabé premenné daného
  tvaru, malé bloky). Ak by tajná inštancia túto štruktúru nemala, nastúpia záložné
  vetvy (prah namiesto skoku, jeden veľký blok s BFGS, pri nesediacom modeli
  $(1+1)$-ES), ktoré sú výrazne slabšie.
- Referencie pre inštancie nad 5 sú najlepšie známe hodnoty, nie skutočné optimá.
- Merania sú z Linuxu (WSL, Python 3.13); na Windows modul `omm_blackbox` blokuje
  Smart App Control.
