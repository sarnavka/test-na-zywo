# Test rozpoznawania liter PJM – opis szczegółowy (dla prowadzącej badanie)

Program sprawdza, jak dobrze system rozpoznaje **16 statycznych liter polskiego
alfabetu palcowego (PJM)** pokazywanych do kamery – najpierw pojedynczo, a na
koniec w długim słowie i krótkim zdaniu:

**A B C E I L M N O P R S T U W Y**

Rozpoznawanie działa dokładnie tak jak w aplikacji: MediaPipe wykrywa 21 punktów
dłoni, a sieć neuronowa (MLP) rozpoznaje literę. Litera jest uznana, gdy ma pewność
co najmniej 0,98 przez 10 kolejnych klatek.

**Program nie zapisuje zdjęć ani nagrań.** Obraz z kamery jest analizowany na
bieżąco i od razu zapominany. Zapisywany jest tylko wynik każdej próby
(jaką literę należało pokazać, jaką rozpoznał program i ile to trwało).

---

## Dla osoby testującej

### 1. Instalacja (tylko za pierwszym razem)

1. Potrzebny jest komputer z **Windows** i **kamerą**.
2. Zainstaluj **Python 3.11** ze strony <https://www.python.org/downloads/>.
   W pierwszym oknie instalatora zaznacz **„Add python.exe to PATH”**.
3. Rozpakuj ten folder w dowolnym miejscu, np. na Pulpicie.

### 2. Uruchomienie

Kliknij dwukrotnie **`uruchom.bat`**.

Za pierwszym razem program sam zainstaluje biblioteki. Trwa to kilka minut
i wymaga internetu. Potem uruchamia się od razu.

Jeśli komputer ma kilka kamer, pojawi się podgląd: wybierz kamerę strzałkami
i zatwierdź klawiszem **Enter**.

### 3. Przebieg testu

Test ma dwie części i trwa razem ok. 12–15 minut.

#### Część 1 – pojedyncze litery (4 rundy po 16 liter = 64 próby)

Jedna **runda** to wszystkie 16 liter w losowej kolejności.

1. Na górze ekranu widać literę do pokazania, np. **„Pokaż literę: M”**.
2. Ułóż dłoń w tę literę i naciśnij **SPACJĘ**.
3. Trzymaj dłoń nieruchomo. Program rozpoznaje literę i sam zapisuje wynik.
   Jeśli w ciągu **5 sekund** niczego nie rozpozna, zapisuje „brak”.
4. Pojawia się kolejna litera.

**Przed każdą rundą program prosi o ustawienie odległości od kamery i światła:**

| Runda | Odległość | Światło | Co pokazuje ekran przed rundą |
|---|---|---|---|
| 1 | **blisko** (ok. 50 cm) | **tylko lampka** | ŚWIATŁO: WYŁĄCZ GÓRNE – TYLKO LAMPKA · ODLEGŁOŚĆ: BLISKO KAMERY |
| 2 | **daleko** (ok. 2× dalej, np. 1 m) | **górne światło** | ŚWIATŁO: WŁĄCZ GÓRNE ŚWIATŁO · ODLEGŁOŚĆ: ODSUŃ SIĘ |
| 3 | **blisko** | górne światło | ODLEGŁOŚĆ: BLISKO KAMERY (światło bez zmian) |
| 4 | **daleko** | **tylko lampka** | ŚWIATŁO: WYŁĄCZ GÓRNE – TYLKO LAMPKA · ODLEGŁOŚĆ: ODSUŃ SIĘ |
| część 2 | **blisko** | **górne światło** | ŚWIATŁO: WŁĄCZ GÓRNE ŚWIATŁO · ODLEGŁOŚĆ: BLISKO KAMERY |

Na ekranie to, co trzeba zmienić, jest **duże i białe**, a to, co zostaje, szare z dopiskiem „(bez zmian)”.

Dzięki temu każda litera jest pokazana 2 razy blisko i 2 razy daleko, 2 razy przy górnym
świetle i 2 razy przy lampce. Potrzebna jest więc **lampka** (biurkowa / boczna).
Jeśli jest dzień i w pokoju jest jasno od okna, przy teście „przy lampce” zasłoń okno, jeśli się da.

Odległość program mierzy sam – jako **wielkość dłoni w obrazie** (odcinek od nadgarstka
do podstawy środkowego palca, w % wysokości obrazu; nie zależy od tego, jaką literę
pokazujesz). Cel: **blisko – co najmniej 15%** (na zdjęciach, na których uczył się
model, mediana to 16%), **daleko – najwyżej 60% tego, co było u Ciebie w rundach „blisko”**
(czyli ok. 1,7 raza dalej). Program pokazuje cel na ekranie.

Ekran zmiany ma pomarańczową ramkę i **nie da się go przeklikać**:
- przez pierwsze **5 sekund** SPACJA nie działa – przeczytaj komunikat, zmień światło
  albo odległość,
- przy zmianie odległości trzymaj dłoń w kadrze – program pokazuje jej wielkość; SPACJA
  działa dopiero, gdy **cel jest osiągnięty** (napis zmienia kolor na zielony),
- jeśli celu nie da się osiągnąć (np. mała przestrzeń), naciśnij **P** („kontynuuj
  mimo to”) – faktyczna wielkość dłoni i tak zapisuje się w wynikach.

Poza tymi zmianami **nie zmieniaj miejsca ani tła** – siedź (stój) cały czas tak samo.
Przed częścią 2 program poprosi o powrót blisko kamery i włączenie górnego światła.

#### Część 2 – słowo i zdanie

Do ułożenia są: słowo **OBSERWATORIUM** i zdanie **TO SIECI NEURONOWE**
(odstępów nie pokazuje się – program je pomija).

1. Naciśnij **SPACJĘ**, żeby zacząć.
2. Układaj kolejne litery, jedna po drugiej. Na dole ekranu widać, co program
   rozpoznaje w tej chwili – tak jak w aplikacji.
3. Gdy program rozpozna właściwą literę, sam przechodzi do następnej
   (zaznaczona na zielono). Jeśli w ciągu **10 sekund** jej nie rozpozna,
   litera liczy się jako nieudana (na czerwono) i program przechodzi dalej.

| Klawisz | Działanie |
|---|---|
| **Spacja** | start próby / słowa; na ekranie zmiany (odległość / światło) – dalej po 5 s (przy odległości: po osiągnięciu celu) |
| **P** | ekran ustawienia odległości: kontynuuj, gdy celu nie da się osiągnąć |
| **R** | przed startem: unieważnia poprzednią próbę i pozwala ją powtórzyć (np. gdy pokazałeś/-aś nie tę literę); w trakcie próby: przerywa ją; w trakcie słowa: zaczyna słowo od nowa |
| **Q** lub **Esc** | kończy test (dotychczasowe wyniki zostają zapisane) |

Wskazówki:
- usiądź ok. 0,5–1 m od kamery, tak żeby cała dłoń była w kadrze;
- napis „dłoń wykryta” w prawym górnym rogu oznacza, że program widzi dłoń;
- pokazuj literę tak, jak zwykle to robisz – nie poprawiaj jej pod program;
- „R” używaj tylko wtedy, gdy pomyliłeś/-aś literę, a nie wtedy, gdy program źle rozpoznał.

### 4. Wysłanie wyników

Po teście w folderze **`wynik`** są pliki `wyniki.csv` i `slowa.csv`.
Kliknij folder `wynik` prawym przyciskiem → **Wyślij do → Folder skompresowany (zip)**
i wyślij powstały plik ZIP.

Jeśli test zostanie przerwany i uruchomiony ponownie, nowe wyniki dopiszą się do
tych samych plików – nic nie ginie. Niedokończone słowo nie jest zapisywane.

---

## Dla prowadzącej badanie: analiza wyników

```
python analiza.py Pawel=wynik_pawel.zip Anna=wynik_anna.zip Nowa=wynik_nowa.zip
```

Każdy argument to jedna osoba: plik ZIP, folder albo plik CSV. Wyniki trafiają
do folderu `analiza/`:

| Plik | Zawartość |
|---|---|
| `raport.txt` | trafność, odsetek „braków”, czas rozpoznania, FPS; wyniki per litera i najczęstsze pomyłki – dla każdej osoby i łącznie |
| `wyniki_osoby.csv` | tabela per osoba (otwiera się w Excelu) |
| `wyniki_litery.csv` | precision / recall / F1 per litera (wszyscy razem) |
| `macierz_pomylek*.png` | macierze pomyłek (łączna i dla każdej osoby) z kolumną „brak” |
| `warunki_prog.csv` | część 1: trafność z progiem i bez progu, przyczyny „braków”, porównanie blisko / daleko i górne światło / lampka, wyniki każdej rundy, wielkość dłoni |
| `slowa_osoby.csv` | część 2: dla każdej osoby i słowa – udane litery, czas, błędne litery po drodze |

Definicje:
- **trafność** = poprawne próby / wszystkie próby („brak” liczy się jako błąd),
- **trafność rozpoznanych** = poprawne / próby, w których program pokazał jakąś literę,
- **czas** = od naciśnięcia spacji do rozpoznania (tylko poprawne próby),
- **trafność bez progu** = litera najczęściej wskazywana przez model w trakcie próby
  (bez progu 0,98) – porównywalna z trafnością offline; różnica pokazuje, ile kosztuje próg,
- **przyczyny „braku”**: *próg* – model wskazywał właściwą literę, ale z pewnością < 0,98;
  *inna* – model wskazywał inną literę; *dłoń* – dłoń ani razu niewykryta,
- w słowach: **litera udana** = właściwa litera rozpoznana w 10 s; **błędne** = inne litery,
  które program pokazał po drodze (poprzednia litera słowa, jeszcze trzymana, się nie liczy).

### Kolumny pliku `wyniki.csv` (część 1)

| Kolumna | Opis |
|---|---|
| `sesja` | identyfikator uruchomienia programu |
| `data_godzina` | czas zakończenia próby |
| `proba` | numer próby w sesji (1–80) |
| `litera_oczekiwana` | litera, którą należało pokazać |
| `litera_rozpoznana` | litera rozpoznana przez program albo `brak` |
| `poprawna` | 1 = dobrze, 0 = źle lub brak |
| `pewnosc` | pewność modelu w chwili rozpoznania |
| `czas_s` | czas od spacji do wyniku [s] |
| `fps` | średnia liczba klatek na sekundę w trakcie próby |
| `dlon_wykryta_proc` | w ilu % klatek próby MediaPipe wykrył dłoń |
| `limit_s`, `prog` | ustawienia testu (5 s, 0,98) |
| `runda` | numer rundy (1–4) |
| `warunki` | odległość: `blisko` (rundy 1 i 3) / `daleko` (rundy 2 i 4) |
| `swiatlo` | `lampka` (rundy 1 i 4) / `gorne` (rundy 2 i 3) |
| `wielkosc_dloni` | średnia wielkość dłoni w próbie [% wysokości obrazu] – miara odległości |
| `jasnosc` | średnia jasność obrazu w próbie (0 = czarny, 255 = biały), informacyjnie |
| `model_litera` | litera najczęściej wskazywana przez model w klatkach z dłonią, bez progu pewności (pusta = dłoń niewykryta) |
| `model_pewnosc_sr` | średnia pewność modelu dla tej litery |

Jeśli w folderze `wynik` jest `wyniki.csv` ze starszej wersji programu (inne kolumny),
program nie dopisuje do niego, tylko zmienia jego nazwę na `wyniki_stara_wersja_<data>.csv`.

### Kolumny pliku `slowa.csv` (część 2, wiersz na literę)

| Kolumna | Opis |
|---|---|
| `sesja`, `data_godzina` | jak wyżej |
| `nr_slowa`, `slowo` | 1 = OBSERWATORIUM, 2 = TO SIECI NEURONOWE |
| `pozycja`, `litera` | numer i litera w słowie (bez odstępów) |
| `udana` | 1 = rozpoznana w limicie, 0 = nie |
| `czas_s` | czas na tę literę [s] |
| `bledne_litery` | inne litery pokazane w tym czasie (oddzielone spacją) |
| `fps`, `dlon_wykryta_proc`, `limit_s`, `prog` | jak wyżej |

---

## Zawartość folderu

| Plik | Opis |
|---|---|
| `test_live.py` | program testowy |
| `analiza.py` | analiza wyników |
| `uruchom.bat` | uruchomienie na Windows (z instalacją bibliotek) |
| `requirements.txt` | potrzebne biblioteki |
| `finger_features.py`, `camera_utils.py` | kopie modułów z aplikacji (cechy palców, wybór kamery) |
| `models/` | model rozpoznawania liter (`pjm_landmarks_lopo_final.keras`, `scaler.json`, lista liter) i model dłoni MediaPipe (`hand_landmarker.task`, Google, licencja Apache 2.0) |
| `fonts/` | czcionka Nunito (licencja SIL OFL, `fonts/OFL.txt`) |
| `wynik/` | tu zapisują się wyniki |

Uruchomienie bez `uruchom.bat` (np. Linux/macOS):

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python test_live.py            # --kamera N pomija wybór kamery
```

---

## Wersja bez instalacji (TestPJM.exe)

`zbuduj_exe.bat` buduje folder z `TestPJM.exe` (PyInstaller) w `..\..\testpjm_build\dist\TestPJM`.
Osoba testująca dostaje ten folder spakowany do ZIP: rozpakowuje i klika `TestPJM.exe`
(instrukcja w `INSTRUKCJA.txt`) – bez instalowania Pythona.

- Sieć MLP jest liczona w numpy (`models/mlp_weights.npz`, wyeksportowane z
  `pjm_landmarks_lopo_final.keras`); wyniki identyczne jak w TensorFlow – sprawdzone na
  4140 zdjęciach (0 różnych predykcji i decyzji progu), na zdjęciach Hanny 89,66%.
- MediaPipe w tej samej wersji co aplikacja (1.2.3).
- `TestPJM.exe --sprawdz` – sprawdza, czy model i MediaPipe się ładują (bez kamery).
- Kamera prosi o format MJPG (30 kl./s zamiast ~10 przy 1280x720); gdy kamera go nie
  obsługuje – ustawienia domyślne.

