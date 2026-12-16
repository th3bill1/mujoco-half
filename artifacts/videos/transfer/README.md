# Filmiki: agent SAC (1M kroków) w zmienionej fizyce

Kazdy klip: 600 kroków = 30 s symulacji, odtwarzane w czasie rzeczywistym (20 fps). Polityka deterministyczna. Dla każdego panelu wybrano ten z 10 epizodów ewaluacji (seedy 100000–100009), który jest najbliższy średniej danego agenta (prędkość i % czasu na plecach), czyli klip pokazuje typowe, a nie wyjątkowe zachowanie. Agent NIE był dotrenowywany w zmienionych warunkach. Czerwony pasek 'NA PLECACH' = |nachylenie tułowia| > 90 °

Liczby poniżej dotyczą tylko tego jednego nagranego klipu; średnie z 10 epizodow sa w `artifacts/results/transfer-sac-long/summary.md`.

| Plik | Co widać | Wynik w klipie |
|---|---|---|
| `01-normalne-seed47.mp4` | Punkt odniesienia: agent w warunkach treningowych. | Normalne warunki (seed 47, epizod 100000): 11.49 m/s, 0.0% na plecach |
| `02-tarcie-x0.1-lod-seed47.mp4` | Bardzo ślisko (lód): nogi się ślizgają, bieg wolniejszy, ale stabilny. | Tarcie podłoża x0,1 (seed 47, epizod 100007): 3.53 m/s, 0.0% na plecach |
| `03-tarcie-x4-seed47.mp4` | Bardzo przyczepne podłoże: nogi się „zakleszczają”, gepard koziołkuje. | Tarcie podłoża x4 (seed 47, epizod 100007): 4.52 m/s, 33.3% na plecach |
| `04-masa-x0.5-lekki-seed47.mp4` | Lżejsze ciało = za dużo mocy: przewraca się na plecy. | Masa ciała x0,5 (seed 47, epizod 100008): 7.87 m/s, 11.5% na plecach |
| `05-masa-x2-ciezki-seed47.mp4` | Cięższe ciało = za mało mocy: stabilnie, ale wolno, drobne kroki. | Masa ciała x2 (seed 47, epizod 100003): 3.63 m/s, 0.0% na plecach |
| `06-miesnie-x0.5-slabe-seed47.mp4` | Słabsze mięśnie: bardzo wolno, szybkie drobne kroki, noga długo na ziemi. | Siła mięśni (gear) x0,5 (seed 47, epizod 100003): 3.11 m/s, 0.0% na plecach |
| `07-miesnie-x1.5-silne-seed47.mp4` | Silniejsze mięśnie: za dużo mocy, niestabilnie, przewraca się. | Siła mięśni (gear) x1,5 (seed 47, epizod 100004): 11.35 m/s, 9.3% na plecach |
| `08-sprezyny-x0-brak-seed47.mp4` | Bez sprężyn w stawach: gepard prawie stoi w miejscu. | Sprężyny w stawach x0 (seed 47, epizod 100000): 2.05 m/s, 0.0% na plecach |
| `09-sprezyny-x2-seed47.mp4` | Dwa razy sztywniejsze stawy: niestabilnie, częściowo na plecach. | Sprężyny w stawach x2 (seed 47, epizod 100009): 3.17 m/s, 36.3% na plecach |
| `10-amortyzatory-x0-brak-seed47.mp4` | Bez tłumienia: ruch się „rozkręca”, gepard się przewraca. | Amortyzatory w stawach x0 (seed 47, epizod 100000): 1.11 m/s, 67.3% na plecach |
| `11-amortyzatory-x2-seed47.mp4` | Dwa razy mocniejsze tłumienie: stabilnie, ale wolno, jak w smole. | Amortyzatory w stawach x2 (seed 47, epizod 100007): 4.91 m/s, 0.0% na plecach |
| `20-porownanie-masa-lekki-normalny-ciezki.mp4` | O3: dwa tryby zawodzenia. Lewo: za dużo mocy (przewraca się). Środek: normalnie. Prawo: za mało mocy (wolno). | Masa ciała x0,5 (seed 47, epizod 100008): 7.87 m/s, 11.5% na plecach<br>Normalne warunki (seed 47, epizod 100000): 11.49 m/s, 0.0% na plecach<br>Masa ciała x2 (seed 47, epizod 100003): 3.63 m/s, 0.0% na plecach |
| `21-porownanie-miesnie-slabe-normalne-silne.mp4` | O3 / H2: to samo zjawisko dla siły mięśni; słabe mięśnie wyglądają jak ciężkie ciało. | Siła mięśni (gear) x0,5 (seed 47, epizod 100003): 3.11 m/s, 0.0% na plecach<br>Normalne warunki (seed 47, epizod 100000): 11.49 m/s, 0.0% na plecach<br>Siła mięśni (gear) x1,5 (seed 47, epizod 100004): 11.35 m/s, 9.3% na plecach |
| `22-porownanie-seedy-amortyzatory-x0.5.mp4` | O4: te same warunki, dwa agenci z prawie identycznym wynikiem w normie. Seed 123 biegnie, seed 47 się przewraca. | Amortyzatory w stawach x0,5 (seed 123, epizod 100008): 9.89 m/s, 0.0% na plecach<br>Amortyzatory w stawach x0,5 (seed 47, epizod 100000): 5.92 m/s, 43.0% na plecach |
