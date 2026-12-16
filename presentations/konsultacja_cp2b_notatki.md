# Notatki na konsultację — 17/18 grudnia 2026

MuJoCo HalfCheetah · Aleksandra Wieczorek, Wojciech Wójcik

Format spotkania: bez slajdów, dyskusja. Cel: pokazać postępy, obserwacje i hipotezy oraz **ustalić konkretny kierunek pracy do stycznia**.

Wszystkie ścieżki są względne do katalogu `mujoco-half/`.

---

## 1. Co zrobiliśmy od ostatniego checkpointu

### 1.1 Agent jest dotrenowany do plateau (uwaga z poprzedniej konsultacji)

Poprzednio: 100 tys. kroków, zwrot ~4 750, krzywa wciąż rosła.
Teraz: **1 mln kroków, 3 niezależne seedy (47, 69, 123)**, ok. 2,3 h na seed.

| Kroki treningu | Zwrot (średnia ± 95% CI, 3 seedy) | Prędkość | Wysiłek na metr |
|---|---|---|---|
| 100 tys. | 5 032 ± 1 046 | 5,5 m/s | 16,1 |
| 250 tys. | 7 209 ± 991 | 7,6 m/s | 10,6 |
| 500 tys. | 9 760 ± 808 | 10,1 m/s | 7,2 |
| 750 tys. | 10 745 ± 905 | 11,1 m/s | 6,5 |
| **1 mln** | **11 443 ± 675** | **11,8 m/s** | **6,1** |

- Ewaluacja: polityka deterministyczna (bez losowości), 10 epizodów na model, stany startowe niewidziane w treningu (seedy 100000–100009).
- Wszystkie 3 seedy kończą w przedziale 11,1–11,6 tys., więc **wynik jest powtarzalny**.
- To poziom wyników SAC raportowanych w literaturze dla 1 mln kroków. Dla tematu zielonego „100% agent” = wynik na poziomie publikacji:

| Źródło | Wersja środowiska | Wynik SAC przy 1 mln kroków | Jak mierzone |
|---|---|---|---|
| Haarnoja et al. 2018, *Soft Actor-Critic Algorithms and Applications* (arXiv:1812.05905), wartość podana w dokumentacji CleanRL | HalfCheetah-v2 | **~11 250** | ewaluacja deterministyczna (tak jak u nas) |
| CleanRL, implementacja referencyjna SAC (docs.cleanrl.dev) | HalfCheetah-v2 | **9 635 ± 1 424** | zwrot treningowy (z losowością), 3 seedy |
| Fujimoto et al. 2023, TD7 (arXiv:2306.02451), podane za źródłem wtórnym, **do sprawdzenia w PDF** | HalfCheetah-v4 | 10 484 ± 659 | ewaluacja deterministyczna |
| **Nasz wynik** | HalfCheetah-v5 | **11 443 ± 675** | ewaluacja deterministyczna, 3 seedy × 10 epizodów |

  Zastrzeżenie: wersje v2/v4/v5 mają tę samą fizykę i nagrodę, ale różnią się szczegółami implementacji (np. wersja MuJoCo), więc porównanie jest orientacyjne, nie 1:1.
- Krzywa się wypłaszcza: między 250k a 500k przyrost to ~2 500, między 750k a 1M już tylko ~700.

📈 Wykresy (z objaśnieniem, jak je czytać):

**A) Krzywa uczenia: `artifacts/plots/sac-long-learning.png`**

- **Oś X:** ile kroków w środowisku agent już przeżył (0 → 1 mln). **Oś Y:** zwrot, czyli jak dobrze biegnie.
- **Niebieska linia:** średni zwrot z treningu dla 3 seedów, wygładzony średnią z 10 epizodów. Pokazuje *jak przebiegała nauka*. W treningu agent jeszcze losuje akcje (eksploruje), więc wynik jest trochę zaniżony.
- **Jasnoniebieskie pasmo:** 95% przedział ufności, czyli jak bardzo seedy się różnią. Wąskie pasmo = trzy niezależne treningi dały prawie to samo.
- **Czarne kropki z wąsami:** ewaluacja zapisanych modeli (100k, 250k, 500k, 750k, 1M) bez losowości, na nowych stanach startowych. To są **właściwe wyniki**, które raportujemy (np. 11 443 na końcu).
- **Pomarańczowa przerywana linia:** stary trening z checkpointu 2 (100k kroków). Kończy się tam, gdzie wtedy przerwaliśmy.

| ✅ Dobrze, gdy | ❌ Źle, gdy |
|---|---|
| krzywa rośnie, a pod koniec się wypłaszcza (malejące przyrosty) | krzywa wciąż stromo rośnie na końcu → trening przerwany za wcześnie (tak było na CP2) |
| pasmo jest wąskie lub się zwęża | pasmo jest szerokie → wynik zależy od szczęścia przy losowaniu seeda |
| kropki ewaluacji leżą na linii treningu albo nieco wyżej (bez losowości agent biega lepiej) | kropki wyraźnie *poniżej* linii → agent działa tylko z losowością albo jest przeuczony na stanach z treningu |
| na końcu brak spadków | krzywa spada po osiągnięciu szczytu → niestabilny trening („zapominanie”) |

**U nas:** wszystko po stronie „dobrze”. Krzywa zwalnia (przyrost na 100k kroków spadł z ~1 000 do ~280), pasmo jest wąskie, kropki leżą nieco nad linią i nie ma końcowego spadku. Pierwsze ~10k kroków to płaska linia na −300: to celowe, agent wtedy działa losowo, żeby zapełnić pamięć doświadczeń.

**B) Krzywe każdego seeda osobno: `artifacts/plots/sac-long-per-seed.png`**

- Ten sam wykres, ale zamiast średniej mamy **3 osobne linie**, po jednej na seed. Służy do oceny **stabilności** (punkt z poprzedniej konsultacji).

| ✅ Dobrze, gdy | ❌ Źle, gdy |
|---|---|
| wszystkie linie mają podobny kształt i kończą blisko siebie | jeden seed odstaje albo „utknął” na niskim poziomie |
| spadki są krótkie i linia szybko wraca do trendu | po spadku linia nie wraca (trwała utrata umiejętności) |

**U nas:** wszystkie 3 seedy kończą w przedziale ~10,7–11,2 tys. (zwrot treningowy). Widać pojedyncze krótkie „zęby” w dół (np. seed 69 ok. 230k i 630k kroków, seed 123 ok. 960k). Za każdym razem linia wraca do trendu w ciągu kilku epizodów. To typowe dla SAC: pojedynczy nieudany epizod, gdy agent się potknie podczas eksploracji, a nie utrata umiejętności.

**C) Prędkość vs. wysiłek: `artifacts/plots/sac-long-speed-vs-effort.png`**

- Każda kropka to agent z innego momentu treningu (100k … 1M), średnio z 3 seedów.
- **Oś X:** średni kwadrat akcji na staw, czyli jak mocno agent „pracuje mięśniami” (0 = nic, 1 = maksymalna siła cały czas). **Oś Y:** prędkość w m/s.
- Czytamy, *w którą stronę* przesuwają się kropki wraz z nauką.

| Kierunek ruchu kropek | Co to znaczy |
|---|---|
| ↖ w górę i w lewo (**u nas**) | szybciej **i** mniejszym wysiłkiem → agent znajduje sprawniejszy chód. Najlepszy możliwy kierunek |
| ↗ w górę i w prawo | szybciej, ale „kupione” większym wysiłkiem → zwykły kompromis prędkość–koszt |
| ↘ w dół i w prawo | wolniej i więcej wysiłku → coś idzie źle (np. agent się szarpie) |

**U nas:** od 100k do 500k kroków kropki przesuwają się mocno w lewo i w górę: prędkość 5,5 → 10,1 m/s, wysiłek 0,73 → 0,61. Od 500k do 1M wysiłek prawie się nie zmienia, a prędkość dalej rośnie do 11,8 m/s. Interpretacja: **do ~500k agent zmienia styl biegu, potem go już tylko doszlifowuje**. Dlatego proponujemy 500k kroków na wariant w eksperymentach (sekcja 4).

⚠️ Ten wykres to nie jest jeszcze front Pareto z pytania badawczego. Tutaj nagroda się nie zmienia, zmienia się tylko etap nauki. Właściwy kompromis prędkość–koszt zobaczymy dopiero w E1, gdy będziemy zmieniać wagę kary.

📋 Tabela: `artifacts/results/sac-long-eval/summary.csv`

### 1.2 Poprawka w algorytmie

Ucięcie epizodu po 1000 krokach było traktowane jak „koniec świata” (critic zakładał, że po tym kroku nie ma już nagród). HalfCheetah nigdy się sam nie kończy, więc to było błędne. Teraz agent poprawnie „liczy przyszłość” także na końcu epizodu. Stare runy (100k) były liczone przed poprawką.

### 1.3 Nowe narzędzia do pytania badawczego

- **Zmiana fizyki** (`src/physics.py`): tarcie podłoża, masa ciała, siła mięśni (`gear`), sztywność i tłumienie stawów. Działa i do treningu, i do ewaluacji. Przetestowane.
- **Cechy chodu** (`src/gait.py`): częstotliwość kroku, kontakt nóg z ziemią, kiwanie tułowia, przewracanie się, wysiłek na metr.
- **Test transferu** (`scripts/evaluate_transfer.py`): agent wytrenowany w normalnych warunkach biegnie w zmienionej fizyce, bez dotrenowywania. Całość liczy się w ~20 s.

---

## 2. Obserwacje

### O1. W trakcie nauki agent staje się jednocześnie szybszy i oszczędniejszy

Prędkość rośnie z 5,5 do 11,8 m/s, a **wysiłek na metr spada z 16 do 6**. Agent nie kupuje prędkości większym sterowaniem, tylko znajduje sprawniejszy sposób biegu. Duża zmiana stylu ruchu dzieje się do ~500k kroków, potem jest już głównie dopracowywanie.

📈 `artifacts/plots/sac-long-speed-vs-effort.png` · 📋 `artifacts/results/sac-long-eval/summary.csv` (kolumna `effort_per_metre`)

### O2. Agent jest odporny na zmianę tarcia, ale bardzo wrażliwy na zmiany ciała

| Zmiana (×wartość domyślna) | Zachowana prędkość |
|---|---|
| Tarcie ×0,25 … ×2 | **90–100%** |
| Tarcie ×0,1 / ×4 | 69% / 20% |
| Masa ×0,75 / ×1,25 | 88% / 78% |
| Masa ×0,5 / ×1,5 / ×2 | 38% / 42% / 28% |
| Siła mięśni ×0,75 / ×1,25 | 56% / 89% |
| Sztywność stawów ×0,5 / ×2 | 39% / 34% |
| Tłumienie stawów ×0,5 / ×2 | 60% / 41% |

Wniosek: polityka jest mocno „dostrojona” do swojego ciała. Zmiana masy, siły mięśni albo sprężystości stawów o 25–50% odbiera 40–80% prędkości, a podłoże w szerokim zakresie prawie nie ma znaczenia.

📈 `artifacts/plots/transfer-sac-long/transfer-speed-retention.png`
📋 `artifacts/results/transfer-sac-long/summary.md` (gotowe tabele dla każdego parametru)

### O3. Dwa różne sposoby, w jakie agent zawodzi

| | „Za dużo mocy” | „Za mało mocy” |
|---|---|---|
| Kiedy | lżejsze ciało (masa ×0,5), silniejsze mięśnie (×1,5), mniejsze tłumienie (×0, ×0,5), bardzo duże tarcie (×4) | cięższe ciało (masa ×1,5, ×2), słabsze mięśnie (×0,5, ×0,75), większe tłumienie (×2) |
| Co się dzieje | **przewraca się na plecy** (np. tarcie ×4: odwrócony przez 58% czasu), mocno kiwa tułowiem | **stabilny, ale wolny**: kroki szybsze, nogi częściej na ziemi, wysiłek na metr 2–6× większy |
| Zmienność | duża (różne epizody i seedy kończą bardzo różnie) | mała (zawsze tak samo wolno) |

🎬 Filmiki (30 s, czas rzeczywisty, opis wszystkich klipów: `artifacts/videos/transfer/README.md`):
- **`artifacts/videos/transfer/20-porownanie-masa-lekki-normalny-ciezki.mp4`**: lżej | normalnie | ciężej obok siebie
- **`artifacts/videos/transfer/21-porownanie-miesnie-slabe-normalne-silne.mp4`**: słabe | normalne | silne mięśnie
- pojedyncze skrajne przypadki: `03-tarcie-x4`, `08-sprezyny-x0-brak`, `10-amortyzatory-x0-brak` (leży na plecach przez ~67% klipu)

Interpretacja (do sprawdzenia): agent nauczył się biegu „na granicy stabilności”, który wykorzystuje całą dostępną moc. Nadmiar mocy go przewraca, niedobór go dławi.

📈 `artifacts/plots/transfer-sac-long/transfer-gait-features.png` (wiersze: wysiłek na metr, częstotliwość kroku, kontakt tylnej nogi, kiwanie tułowia, % czasu na plecach)

#### Jak czytać wykres cech chodu (`transfer-gait-features.png`)

To siatka 5 × 5 małych wykresów. Wykres pokazuje, **jak zmienia się sposób biegania** naszego agenta (wytrenowanego w normalnych warunkach), gdy zmienimy mu fizykę. Nie pokazuje, jak szybko biega, bo to jest na wykresie prędkości.

**Kolumny = który parametr zmieniamy:**

| Kolumna | Co zmieniamy |
|---|---|
| Floor friction | tarcie podłoża (×0,1 = lód, ×4 = bardzo przyczepne) |
| Body mass | masa ciała (domyślnie 14 kg) |
| Actuator strength (gear) | siła „mięśni”: ile momentu siły daje jedna jednostka akcji |
| Joint stiffness | **sprężyny** w stawach, które ciągną nogę do pozycji neutralnej (jak ścięgna) |
| Joint damping | **amortyzatory** w stawach, które hamują szybkie ruchy i gaszą drgania |

**Oś X:** mnożnik względem wartości domyślnej. ×1 = normalny gepard (zaznaczony **kropkowaną pionową linią**), ×2 = dwa razy więcej, ×0,5 = połowa, **×0 = całkowicie wyłączone** (np. brak sprężyn). Oś jest logarytmiczna, więc ×0,5 i ×2 są w tej samej odległości od ×1.

**Linie i pasma:** **niebieska linia** to średnia z 3 agentów (seedów), **jasnoniebieskie pasmo** to 95% przedział ufności, **szare cienkie linie** to każdy agent osobno. Szerokie pasmo albo rozjechane szare linie oznaczają, że agenci reagują różnie, a to jest obserwacja O4.

**Wiersze = cechy chodu.** Każdy wiersz ma własną skalę osi Y.

| Wiersz | Co mierzy | Wartość normalna (×1) | Co znaczy wzrost |
|---|---|---|---|
| 1. Effort per metre (log) | ile wysiłku (suma kwadratów akcji) agent zużywa na 1 m drogi. **Skala logarytmiczna**: każda linia siatki to kolejne ×2 / ×5 | ~6 | bieg nieefektywny: dużo pracy, mało drogi |
| 2. Stride frequency [Hz] | ile kroków na sekundę (z ruchu tylnego uda) | ~3,1 | szybsze, krótsze kroki („drobienie”) |
| 3. Back-leg duty factor | jaką część czasu tylna noga dotyka ziemi | ~0,06* | noga dłużej na ziemi, bieg bardziej „pchający”, mniej „skaczący” |
| 4. Torso pitch std [rad] | jak bardzo tułów kiwa się przód/tył | ~0,11 | ruch niestabilny, tułów się buja |
| 5. Upside-down [% steps] | jaki % czasu gepard leży na plecach | 0% | przewrócił się, bieg się „zepsuł” |

\* zaniżone, bo kontakt sprawdzamy co 5 klatek fizyki (patrz sekcja 6). Porównujemy więc tylko względnie.

**Jak ocenić, czy coś jest dobrze, czy źle:**

| ✅ Bieg zachowany | ⚠️ Bieg nieefektywny („za mało mocy”) | ❌ Bieg niestabilny („za dużo mocy”) |
|---|---|---|
| linie płaskie, blisko wartości przy ×1 | rośnie wiersz 1 (wysiłek), często też 2 (częstotliwość) i 3 (kontakt z ziemią) | rosną wiersze 4 (kiwanie) i 5 (na plecach); wiersz 2 staje się chaotyczny (szerokie pasmo) |

**Co widać u nas:**

- **Tarcie (kolumna 1):** wszystkie wiersze płaskie od ×0,1 do ×2, więc agent biega tak samo. Dopiero przy ×4 skok w wierszach 4 i 5: kiwanie 0,11 → 0,83, na plecach 58% czasu. Za duża przyczepność „podcina” nogi i gepard koziołkuje.
- **Masa (kolumna 2):** wyraźny kształt litery U w wierszu 1. *Lżej* (×0,5): kiwanie 0,77, na plecach 29%, czyli za dużo mocy na lekkie ciało. *Ciężej* (×1,5, ×2): wysiłek rośnie 2,5–4×, kontakt tylnej nogi 0,06 → 0,21, nie przewraca się. Stabilnie, ale ciężko.
- **Siła mięśni (kolumna 3):** odbicie lustrzane masy. *Słabsze* (×0,5): wysiłek ~6× większy (35 na metr), kroki szybsze (3,9 Hz), noga dużo częściej na ziemi (0,35). *Silniejsze* (×1,5): kiwanie i przewracanie (18%). Masa ×2 i siła ×0,5 dają podobny efekt, bo w obu przypadkach spada **stosunek siły do masy**. To jest podstawa hipotezy H2.
- **Sprężyny (kolumna 4):** ×0 (brak sprężyn) daje wysiłek ~175 na metr, czyli prawie 30× więcej niż normalnie. Gepard prawie stoi. Agent najwyraźniej **wykorzystuje sprężyny do biegu**, podobnie jak zwierzęta ścięgna (magazynują i oddają energię). Przy ×2 jeden z agentów zaczyna się przewracać, inne nie (szerokie pasmo).
- **Amortyzatory (kolumna 5):** ×0 i ×0,5 (słabsze tłumienie): kiwanie 1,28 i przewracanie ~52%. Bez gaszenia drgań ruch się „rozkręca”. ×2 (mocniejsze tłumienie): stabilnie, ale wysiłek ~2,7× większy, bo nogi „brną jak w smole”.

**Najważniejszy wniosek z tego wykresu (O3):** zmiany w jedną stronę (więcej mocy / mniej oporu) psują **stabilność** (wiersze 4–5), a zmiany w drugą stronę (mniej mocy / więcej oporu) psują **efektywność** (wiersze 1–3). To dwa różne tryby zawodzenia, a nie jeden „ogólny spadek wyników”.

### O4. Seedy z takim samym wynikiem mają różną odporność

W normalnych warunkach wszystkie 3 seedy biegną 11,5–12 m/s. W zmienionej fizyce różnią się mocno:

| Warunek | seed 123 | seed 47 | seed 69 |
|---|---|---|---|
| Tłumienie ×0,5 | **88%**, nie przewraca się | **28%**, na plecach 51% czasu | 65% |
| Tarcie ×0,1 | 74% | 54% | 80% |
| Sztywność ×2 | 43% | 19%, na plecach 48% czasu | 39% |

Sam wynik w normalnych warunkach **nie mówi**, który agent poradzi sobie w nowych. To bezpośrednio dotyczy drugiej części pytania badawczego: czy po **cechach chodu** da się to przewidzieć?

📋 `artifacts/results/transfer-sac-long/per_model.csv` (każdy seed osobno)

🎬 **`artifacts/videos/transfer/22-porownanie-seedy-amortyzatory-x0.5.mp4`**: te same warunki, seed 123 (lewo) biegnie 9,9 m/s, seed 47 (prawo) 5,9 m/s i 43% klipu na plecach.

---

## 3. Hipotezy (z przewidywaniami, przed eksperymentami)

| # | Hipoteza | Przewidywanie | Dlaczego tak myślimy |
|---|---|---|---|
| H1 | Większa kara za sterowanie → wolniejszy, ale oszczędniejszy agent | Prędkość i wysiłek na metr spadają monotonicznie z `ctrl_cost_weight`. Przy karze 0 możliwy dziwny chód (np. bieg na plecach) | Kara bezpośrednio „kosztuje” duże akcje, więc optymalny kompromis przesuwa się w stronę mniejszej mocy |
| H2 | **Interakcja kary z ciałem**: ta sama kara „boli” bardziej przy słabszych mięśniach lub cięższym ciele | Spadek prędkości od kary jest większy przy `gear` ×0,75 lub masie ×1,5 niż w warunkach domyślnych (linie na wykresie interakcji nie są równoległe) | Kara liczona jest od **akcji** ∈ [−1, 1], a moment siły = `gear × akcja`. Słabsze mięśnie lub cięższe ciało wymagają większych akcji przy tej samej prędkości |
| H3 | **Agent trenowany z większą karą jest odporniejszy** w nowej fizyce | Mniejsza utrata prędkości i rzadsze przewracanie przy masie ×0,5 / tłumieniu ×0,5 | Wynika z O3: agent z karą nie korzysta z pełnej mocy, więc ma „zapas” i nie biega na granicy stabilności |
| H4 | **Cechy chodu przewidują odporność** | Agenci z mniejszym kiwaniem tułowia (`pitch_std`) i mniejszym wysiłkiem na metr tracą mniej prędkości w nowej fizyce | Wynika z O3 i O4: przewracanie się poprzedza duże kiwanie tułowia |
| H5 | Agent trenowany w zmienionym ciele (np. masa ×1,5) wypracuje **inny chód**, a nie tylko wolniejszą wersję tego samego | Inna częstotliwość kroku, inny kontakt nóg z ziemią | Optymalny chód zależy od relacji siły do masy, podobnie jak u zwierząt różnej wielkości |

---

## 4. Proponowany plan eksperymentów do stycznia

Budżet na jeden wariant: **500 tys. kroków** (z O1: do tego momentu kształtuje się styl chodu). Każdy wariant × 3 seedy. Na naszym komputerze ok. 15–18 runów na noc.

| Etap | Eksperyment | Runy | Hipotezy |
|---|---|---|---|
| E1 | Sweep kary `ctrl_cost_weight` ∈ {0; 0,05; 0,1; 0,25; 0,5; 1,0}, fizyka domyślna | 15 (+ warunek 0,1 już mamy) | H1 |
| E2 | Interakcja: kara {0; 0,1; 0,5} × siła mięśni `gear` {×0,75; ×1; ×1,25} | 18 | H2, H5 |
| E3 | Interakcja: kara {0; 0,1; 0,5} × masa {×0,75; ×1; ×1,5} | 18 | H2, H5 |
| E4 | Transfer: każdy agent z E1–E3 w zmienionej fizyce (bez treningu, minuty) + regresja „cechy chodu → odporność” | — | H3, H4 |
| E5 | Eksperyment z hipotezą wynikającą z E1–E4 (wymóg kursu) | ~10–15 | nowa |

Tarcie zostawiamy jako warunek kontrolny, bo agent jest na nie mało wrażliwy (O2).

Wykresy, które planujemy:
- front prędkość vs. wysiłek dla każdej kary;
- wykresy interakcji (linie równoległe = brak interakcji);
- heatmapa „trenowany w A → testowany w B”;
- cechy chodu vs. odporność;
- filmiki różnych stylów biegu.

---

## 5. Pytania do prowadzącej

1. Czy zgadza się, żeby **interakcje badać na masie i sile mięśni zamiast tarcia**, skoro tarcie prawie nie wpływa na agenta?
2. Czy **500 tys. kroków** na wariant i **3 seedy** to akceptowalny budżet? Przy 3 seedach przedziały ufności są szerokie.
3. Czy wystarczy **SAC**, czy oczekuje porównania z **PPO** (wspominała o tym na poprzedniej konsultacji)?
4. Czy „nowe warunki fizyczne” w drugiej części pytania to dla niej **zmiana parametrów bez dotrenowania** (tak jak w naszym teście transferu), czy coś innego?
5. Kiedy i w jakiej formie dostaniemy **zestaw testowy**?

---

## 6. Zastrzeżenia (warto powiedzieć uczciwie)

- **3 seedy** to mało: kierunki efektów są wyraźne, ale przedziały ufności szerokie.
- **Kontakt nóg z ziemią jest zaniżony**: sprawdzamy go co 5 klatek fizyki, więc krótkie uderzenia stopy umykają. Do porównań między warunkami się nadaje, jako wartość bezwzględna nie. Poprawimy przed eksperymentami.
- Test transferu zmienia **jeden parametr naraz**. Kombinacje (np. lżej i śliskiej jednocześnie) jeszcze nie były sprawdzane.

---

## 7. Słowniczek

- **Zwrot (return)** – suma nagród w epizodzie (1000 kroków). Nagroda = prędkość − 0,1 × (suma kwadratów akcji).
- **Seed** – ziarno losowości. Różne seedy = niezależne powtórzenia eksperymentu.
- **95% CI (przedział ufności)** – zakres, w którym z 95% pewnością leży prawdziwa średnia. Przy 3 seedach jest szeroki.
- **Ewaluacja deterministyczna** – agent bierze zawsze „najlepszą” akcję zamiast losować; mierzymy to, czego się nauczył.
- **Wysiłek na metr** – suma kwadratów akcji w epizodzie / przebyty dystans. Im mniej, tym oszczędniejszy bieg (odpowiednik „kosztu transportu” w biologii).
- **`ctrl_cost_weight`** – waga kary za sterowanie w nagrodzie (domyślnie 0,1).
- **`gear`** – „siła mięśni”: ile momentu siły daje jedna jednostka akcji.
- **Duty factor** – jaką część czasu noga dotyka ziemi.
- **Częstotliwość kroku** – ile kroków na sekundę (liczona z ruchu uda).
- **Kiwanie tułowia (pitch std)** – jak bardzo tułów kołysze się przód/tył; duże wartości poprzedzają przewrócenie.
- **Transfer (zero-shot)** – sprawdzenie agenta w innych warunkach niż te, w których się uczył, bez dotrenowania.
- **Interakcja** – efekt jednego parametru zależy od wartości drugiego (np. kara działa inaczej przy słabszych mięśniach).
- **Front Pareto** – zbiór najlepszych kompromisów: nie da się być szybszym bez zwiększenia wysiłku.
