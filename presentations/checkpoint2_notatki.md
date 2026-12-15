# Notatki do prezentacji — Checkpoint 2
MuJoCo HalfCheetah | 3 grudnia 2026

---

## Slajd 1 — Tytuł

Projekt dotyczy uczenia geparda 2D w symulatorze fizyki MuJoCo — agent steruje sześcioma stawami i musi nauczyć się biec jak najszybciej w prawo. Temat zielony, więc główne pytanie badawcze skupia się na tym, jak zmiana kary za sterowanie wpływa na zachowanie agenta. Dziś pokazujemy, że mamy działającego agenta i kompletny potok eksperymentalny.

---

## Slajd 2 — Dlaczego SAC, a nie inny algorytm?

Zanim powiemy jak SAC działa, warto uzasadnić dlaczego wybraliśmy właśnie ten algorytm, a nie coś prostszego.

Pierwsze ograniczenie wynika z samego środowiska: HalfCheetah ma sześć stawów, każdy sterowany ciągłą wartością z przedziału [−1, 1]. DQN wymaga skończonej listy akcji — tutaj byłoby ich nieskończenie wiele, więc DQN odpada całkowicie.

PPO byłoby wykonalne — obsługuje ciągłe akcje — ale jest algorytmem on-policy. Oznacza to, że po każdej aktualizacji sieci stare próbki są bezużyteczne i trzeba je wyrzucić. Przy epizodach długości 1000 kroków zbieranie nowych danych jest kosztowne, więc taka rozrzutność boli.

TD3 to bliski kuzyn SAC i też by działał. Różnica jest subtelna: TD3 ma deterministyczną politykę, więc eksploracja musi być dodana sztucznie z zewnątrz. SAC ma eksplorację wbudowaną — wynika z losowości polityki Gaussa.

SAC łączy to wszystko: off-policy (replay buffer, efektywne dane), ciągła polityka stochastyczna (wbudowana eksploracja) i automatyczna regulacja entropii (nie trzeba ręcznie dobierać żadnego parametru eksploracji). Dlatego jest standardowym wyborem dla zadań ciągłego sterowania w MuJoCo.

---

## Slajd 3 — Jak działa SAC

Cel SAC to maksymalizacja sumy nagród plus entropii polityki — to wzór na slajdzie. Entropia mierzy losowość: wysokia entropia oznacza, że agent robi różnorodne akcje. Parametr α balansuje między eksploracją a eksploitacją i jest uczony automatycznie.

Implementacja składa się z trzech bloków.

**Actor** to polityka — dostaje 17 liczb (obserwację) i zwraca 6 liczb (sterowanie stawami). Ale nie zwraca jednej konkretnej liczby — zwraca środek i odchylenie rozkładu Gaussa dla każdego stawu. W trybie treningowym losujemy z tego rozkładu, żeby agent eksplorował. W trybie ewaluacji bierzemy sam środek. Na końcu jest `tanh`, który ściska wynik do [−1, 1].

**Twin critics** to dwie niezależne sieci, które oceniają ile warta jest akcja w danym stanie — Q(s, a). Mamy dwie, żeby unikać przeszacowania: zawsze bierzemy minimum z obu. Bez tego agent byłby zbyt optymistyczny i trening by się destabilizował.

**Miękka aktualizacja** sieci docelowej sprawia, że punkt odniesienia dla Q-wartości przesuwa się powoli, a nie skacze gwałtownie — to klucz do stabilności całego algorytmu.

---

## Slajd 4 — Co zrealizowaliśmy

Kluczowa decyzja: napisaliśmy SAC od zera w PyTorchu zamiast używać gotowej biblioteki jak Stable-Baselines3. To dało nam pełną kontrolę nad kodem — każdy fragment rozumiemy i możemy go modyfikować na potrzeby eksperymentów.

Potok eksperymentalny jest konfigurowalny przez pliki YAML: można zmienić dowolny hiperparametr bez dotykania kodu, uruchomić wiele seedów jedną komendą, a każdy seed dostaje własny katalog z checkpointami i metrykami.

---

## Slajd 5 — Konfiguracja treningu

Przez pierwsze 10 000 kroków agent działa losowo — to faza zapełniania replay bufora. Gdyby zaczął się uczyć wcześniej, mini-paczki byłyby zbyt podobne do siebie i sieć uczyłaby się na przykładach bez zróżnicowania.

Gamma 0,99 oznacza, że nagroda sto kroków w przyszłości jest warta 37% nagrody natychmiastowej. To wysoka wartość — agent ma planować długoterminowo, nie tylko chwilowy zysk.

Trzy różne ziarna (47, 69, 123) to powtórzenia eksperymentu z różnymi inicjalizacjami losowymi. Jeśli wyniki są podobne dla wszystkich seedów, algorytm jest stabilny. Jeśli mocno się różnią — mamy problem z powtarzalnością.

---

## Slajd 6 — Wyniki: SAC vs agent losowy

To jest centralna odpowiedź na pytanie "czy agent działa". I działa.

Agent losowy cofa się — dosłownie. Próbkuje akcje niezależnie dla każdego stawu, więc stawy "szarpią" w przypadkowych kierunkach, gepard traci równowagę i przesuwa się w lewo. Stąd ujemna prędkość i zwrot −314.

SAC po 100 000 krokach treningu utrzymuje prędkość ponad 5 m/s przez cały epizod i pokonuje 262 metry. Zwrot 4747 to poprawa o ponad 15 razy.

Ważny szczegół: ewaluacja jest deterministyczna — brak szumu, brak eksploracji. To czysty pomiar tego czego agent się nauczył.

---

## Slajd 7 — Krzywa uczenia

Na wykresie widać historię treningu dla trzech seedów.

Na początku krzywa jest płaska i niska — to pierwsze 10 epizodów, kiedy agent działa losowo i bufor się zapełnia. Potem sieć zaczyna się uczyć i krzywa rośnie.

Pasmo wokół krzywej to odchylenie standardowe między seedami 47, 69 i 123. Wąskie pasmo oznacza, że trzy niezależne treningi dały podobne wyniki — algorytm jest stabilny i powtarzalny.

Gdyby pasmo było szerokie lub krzywe różniły się kształtem, oznaczałoby to, że wyniki zależą mocno od losowej inicjalizacji — to sygnał ostrzegawczy.

---

## Slajd 8 — Metodologia ewaluacji

Ewaluacja i trening są całkowicie rozdzielone — to ważne, żeby wyniki były wiarygodne.

Model po treningu jest ładowany z pliku. Działa deterministycznie: zamiast losować z rozkładu Gaussa, bierze wartość oczekiwaną (środek rozkładu). Nie ma żadnego dalszego uczenia.

Seed ewaluacji (42) jest inny niż seedy treningowe (47, 69, 123) — testujemy na stanach startowych, których agent nie widział podczas treningu.

Mierzymy nie tylko zwrot, ale też składowe: nagrodę za prędkość i koszt sterowania osobno. To będzie kluczowe w eksperymentach, gdzie będziemy zmieniać wagę kary — żeby porównywać uczciwie niezależnie od wag nagrody.

---

## Slajd 9 — Plan dalszych prac

Teraz mamy działającego agenta — to baza do właściwych eksperymentów.

Pytanie badawcze: jak zmiana wagi kary za sterowanie (`ctrl_cost_weight`) wpływa na zachowanie agenta? Hipoteza: mniejsza kara → agent szybszy, ale bardziej "energochłonny" (większe akcje). Przy zerowej karze może pojawić się reward hacking — agent znajdzie sposób na wysoką nagrodę, który nie wygląda jak normalne bieganie.

Plan: sweep po trzech wartościach `ctrl_cost_weight` (0.0, 0.1, 0.5), wszystko inne stałe, trzy seedy każdy.

Drugi kierunek to tarcie — MuJoCo pozwala zmodyfikować właściwości fizyczne modelu przez plik XML (parametry tarcia podłoża i stawów). Hipoteza: mniejsze tarcie → gepard ślizga się, agent musi wypracować inną strategię ruchu niż na normalnym podłożu.

Po wynikach sformułujemy hipotezę uzupełniającą i zrobimy jeden dodatkowy kontrolowany eksperyment.

Termin raportu końcowego: 21 stycznia 2027.
