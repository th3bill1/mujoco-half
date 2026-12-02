# Notatki do prezentacji — Checkpoint 2
MuJoCo HalfCheetah | 3 grudnia 2026

---

## Slajd 1 — Tytuł

Przedstawiamy drugi punkt kontrolny projektu. Zadanie to sterowanie gepiardem 2D w symulatorze MuJoCo — agent musi nauczyć się biec jak najszybciej w prawo.

---

## Slajd 2 — Dlaczego SAC, a nie inny algorytm?

**DQN** (Deep Q-Network) działa tylko wtedy, gdy liczba możliwych akcji jest skończona i mała — np. góra/dół/lewo/prawo. HalfCheetah ma sześć stawów z wartościami ciągłymi, więc DQN w ogóle nie wchodzi w grę.

**PPO** (Proximal Policy Optimization) jest algorytmem on-policy: po każdej aktualizacji sieci stare próbki są wyrzucane. Przy epizodach długości 1000 kroków to ogromne marnotrawstwo danych.

**TD3** (Twin Delayed DDPG) jest bliskim kuzynem SAC — też ma twin critics i replay buffer, ale używa deterministycznej polityki. SAC jest bardziej stabilny, bo losowość polityki pełni rolę wbudowanej eksploracji.

**SAC** (Soft Actor-Critic): cel to maksymalizacja nagrody *i* entropii polityki jednocześnie. Entropia mierzy losowość — im większa, tym bardziej zróżnicowane akcje. Parametr α (temperatura) balansuje między tymi dwoma celami i jest uczony automatycznie, więc nie trzeba go ręcznie dobierać.

---

## Slajd 3 — Jak działa SAC

**Actor** to sieć neuronowa, która dostaje obserwację 17-wymiarową i zwraca parametry rozkładu Gaussa (średnią i odchylenie dla każdego ze stawów). Próbkujemy z tego rozkładu i ściskamy przez `tanh`, żeby akcja trafiła do [−1, 1].

**Twin critics**: mamy dwie niezależne sieci Q1 i Q2. Przy obliczaniu wartości docelowej bierzemy min(Q1, Q2) — to zapobiega systematycznemu przeszacowaniu, które destabilizuje trening.

**Replay buffer** pozwala wielokrotnie trenować na tych samych przejściach. Zamiast uczyć się tylko z ostatnich akcji, losujemy mini-paczki ze 100 000 przechowywanych przejść.

**Miękka aktualizacja** (τ = 0,005): sieć docelowa przesuwa się wolno w stronę sieci aktualnej, co stabilizuje trening: θ_target ← (1−τ)·θ_target + τ·θ.

**Auto-α**: parametr temperatury jest uczony tak, żeby entropia polityki była bliska wartości docelowej −|A| = −6. Dzięki temu nie trzeba ręcznie dobierać α.

---

## Slajd 4 — Co zrealizowaliśmy

Nie korzystamy z biblioteki Stable-Baselines3 — cały SAC napisany od zera w PyTorchu. Dzięki temu mamy pełną kontrolę nad kodem i możemy go modyfikować na potrzeby eksperymentów. Pliki konfiguracyjne YAML pozwalają zmieniać hiperparametry bez edycji kodu.

---

## Slajd 5 — Konfiguracja treningu

**learning_starts**: przez pierwsze 10 000 kroków agent wykonuje losowe akcje — zapełnia replay buffer zanim zacznie się uczenie. Dzięki temu pierwsze mini-paczki są zróżnicowane.

**gamma = 0,99**: nagroda za 100 kroków w przyszłości jest warta 0,99^100 ≈ 37% nagrody natychmiastowej. Wysoka wartość zachęca do myślenia długoterminowego.

**Trzy ziarna** (47, 69, 123): każdy trening startuje z innym ziarnem losowości. Pozwala to ocenić stabilność algorytmu — czy wyniki są powtarzalne niezależnie od inicjalizacji.

---

## Slajd 6 — Wyniki: SAC vs agent losowy

Agent losowy próbkuje każdą z 6 składowych akcji niezależnie i jednostajnie z [−1, 1]. W efekcie stawy "szarpią" w losowych kierunkach — gepard nie tylko nie biegnie, ale aktywnie cofa się. Stąd ujemna prędkość i ujemny zwrot.

SAC po 100 000 krokach treningu potrafi utrzymać prędkość ~5,2 m/s przez cały epizod 1000 kroków. Pokonuje 262 metry.

Odchylenie standardowe ±143 przy średniej 4747 to ok. 3% — wyniki są bardzo stabilne między kolejnymi epizodami ewaluacji.

Uwaga: ewaluacja jest deterministyczna (brak szumu eksploracji, `deterministic=True`).

---

## Slajd 7 — Krzywa uczenia (3 ziarna)

Oś X: numer epizodu (jeden epizod = 1000 kroków środowiskowych).
Oś Y: zwrot z epizodu (suma nagród).

Przez pierwsze ~10 epizodów agent działa losowo (faza zapełniania bufora, brak aktualizacji sieci). Potem krzywa zaczyna rosnąć.

Pasmo (odch. std.) mówi nam, jak bardzo wyniki różnią się między ziarnami — wąskie pasmo oznacza stabilny algorytm.

Wykres generujemy komendą:
```
python scripts/make_plots.py --run-dir artifacts/runs/sac-multi --output artifacts/plots/sac-learning.png
```

---

## Slajd 8 — Metodologia ewaluacji

Kluczowe: ewaluacja jest całkowicie oddzielona od treningu. Załadowany model działa deterministycznie — zamiast próbkować z rozkładu Gaussa, bierze wartość oczekiwaną (środek rozkładu). To eliminuje losowość i daje powtarzalne wyniki.

Seed ewaluacji (42) jest inny niż seedy treningowe (47, 69, 123), żeby nie testować na danych z treningu.

---

## Slajd 9 — Plan dalszych prac

Pytanie badawcze (temat zielony): jak zmiana wagi kary za sterowanie wpływa na zachowanie agenta?

Hipoteza wstępna: mniejszy `ctrl_cost_weight` sprawi, że agent będzie szybszy, ale będzie używał bardziej agresywnych akcji (większy ||a_t||²). Przy zerowej karze może pojawić się reward hacking.

Wszystkie eksperymenty trzymamy pod kontrolą: te same hiperparametry SAC, te same ziarna, ta sama liczba kroków. Zmieniamy tylko jedną zmienną na raz.

Raport końcowy po polsku + prezentacja; termin: 21 stycznia 2027.
