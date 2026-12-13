"""
Test rozpoznawania statycznych liter PJM na żywo (kamera).

Rozpoznawanie działa dokładnie tak jak w aplikacji (model landmarków
MediaPipe + MLP, próg pewności 0.98, ta sama litera przez 10 kolejnych klatek).

Część 1 – pojedyncze litery: 4 rundy (runda = 16 liter w losowej kolejności).
  Rundy: 1 blisko + lampka, 2 daleko + jasne (górne) światło, 3 blisko +
  jasne, 4 daleko + lampka. Część 2 – blisko, przy jasnym świetle. Odległość program
  mierzy sam (wielkość dłoni w obrazie) i czeka, aż osoba się ustawi; przed
  każdą rundą ekran zmiany jest zablokowany na 5 s.
  Po naciśnięciu SPACJI próba kończy się sama: pierwszą stabilnie rozpoznaną
  literą albo po 5 s wynikiem „brak”. Zapisywana jest też litera najczęściej
  wskazywana przez model bez progu pewności – pozwala odróżnić „brak” przez
  próg od błędu modelu. Wyniki: wynik/wyniki.csv.
Część 2 – długie słowo OBSERWATORIUM i krótkie zdanie TO SIECI NEURONOWE
  (odstępy pomijane), jak w aplikacji: osoba układa kolejne litery, program
  przechodzi dalej sam, gdy rozpozna właściwą literę, albo po 10 s (litera
  nieudana). Na bieżąco widać, co program rozpoznaje.
  Wyniki: wynik/slowa.csv (wiersz na literę).

Nie są zapisywane żadne zdjęcia ani nagrania. Kolejne uruchomienia dopisują
się na końcu plików.

Klawisze:
  SPACJA   – start próby / słowa; na ekranie zmiany (odległość / światło)
             działa po 5 s (przy odległości: gdy cel osiągnięty)
  P        – ekran odległości: kontynuuj, choć celu nie da się osiągnąć
  R        – przed startem: unieważnij poprzednią próbę i powtórz ją;
             w trakcie próby: przerwij ją (nic nie jest zapisywane);
             w trakcie słowa: zacznij słowo od nowa
  Q / Esc  – zakończ (zapisane wyniki zostają)

Uruchomienie:  python test_live.py              (albo uruchom.bat na Windows)
               python test_live.py --kamera 1   (pomija wybór kamery)
"""
import os
import sys
import csv
import json
import time
import random
import argparse
import datetime
from functools import lru_cache

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Folder programu: przy wersji .exe (PyInstaller) – folder z plikiem .exe
HERE = (os.path.dirname(sys.executable) if getattr(sys, 'frozen', False)
        else os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from finger_features import compute_finger_features            # noqa: E402
from camera_utils import find_cameras, open_camera, select_camera_visually  # noqa: E402

# ── USTAWIENIA (takie same jak w aplikacji: app.py, tryb landmarków) ──
CONF_THRESHOLD = 0.98   # LM_CONF_THRESHOLD w app.py
STABLE_FRAMES  = 10     # LM_STABLE_FRAMES w app.py
TIME_LIMIT     = 5.0    # [s] limit jednej próby (część 1)
# Warunki kolejnych rund (runda = 16 liter): (odległość, światło). Przy każdej zmianie
# odległość: blisko – daleko – blisko – daleko; światło: lampka – jasne – jasne – lampka.
ROUNDS         = [('blisko', 'lampka'), ('daleko', 'gorne'),
                  ('blisko', 'gorne'), ('daleko', 'lampka')]
WORDS_COND     = ('blisko', 'gorne')       # warunki części 2 (słowo i zdanie)
LIGHT_LABEL    = {'gorne': 'górne światło', 'lampka': 'tylko lampka'}
# teksty ekranu zmiany: co zrobić (gdy się zmienia) / jak jest (gdy bez zmian)
LIGHT_DO       = {'gorne': 'WŁĄCZ GÓRNE ŚWIATŁO', 'lampka': 'WYŁĄCZ GÓRNE – TYLKO LAMPKA'}
LIGHT_KEEP     = {'gorne': 'górne światło', 'lampka': 'tylko lampka'}
DIST_DO        = {'blisko': 'BLISKO KAMERY (ok. 50 cm)', 'daleko': 'ODSUŃ SIĘ (ok. 2× dalej)'}
DIST_KEEP      = {'blisko': 'blisko', 'daleko': 'daleko'}
# Wielkość dłoni = odległość nadgarstek – podstawa środkowego palca jako % wysokości
# obrazu (nie zależy od układu palców, więc mierzy odległość od kamery).
# Na zdjęciach treningowych: mediana 16%, 95% zdjęć powyżej 8%.
CLOSE_MIN      = 15     # [%] „blisko”: dłoń co najmniej tak duża (jak typowo w treningu)
FAR_RATIO      = 0.6    # „daleko”: dłoń najwyżej 60% wielkości z rund 1–2 (ok. 1,7× dalej)
CHANGE_MIN_WAIT = 5.0   # [s] tyle co najmniej trwa ekran zmiany odległości / światła (SPACJA nieaktywna)
WORDS          = ['OBSERWATORIUM', 'TO SIECI NEURONOWE']   # część 2 (odstępy są pomijane)
WORD_LETTER_LIMIT = 10.0  # [s] na jedną literę słowa i zdania

MODEL_DIR   = os.path.join(HERE, 'models')
RESULT_DIR  = os.path.join(HERE, 'wynik')
RESULT_FILE = os.path.join(RESULT_DIR, 'wyniki.csv')
WORDS_FILE  = os.path.join(RESULT_DIR, 'slowa.csv')
FONT_FILE   = os.path.join(HERE, 'fonts', 'Nunito-SemiBold.ttf')
FONT_BOLD   = os.path.join(HERE, 'fonts', 'Nunito-ExtraBold.ttf')
WINDOW      = 'Test liter PJM'

CSV_FIELDS = ['sesja', 'data_godzina', 'proba', 'litera_oczekiwana', 'litera_rozpoznana',
              'poprawna', 'pewnosc', 'czas_s', 'fps', 'dlon_wykryta_proc', 'limit_s', 'prog',
              'runda', 'warunki', 'swiatlo', 'wielkosc_dloni', 'jasnosc', 'model_litera',
              'model_pewnosc_sr']
# warunki:          odległość: blisko (rundy 1 i 3) / daleko (rundy 2 i 4)
# swiatlo:          lampka (rundy 1 i 4) / gorne (rundy 2 i 3)
# wielkosc_dloni:   średnia wielkość dłoni w próbie [% wysokości obrazu] – miara odległości
# jasnosc:          średnia jasność obrazu w próbie (0–255), informacyjnie
# model_litera:     litera najczęściej wskazywana przez model w klatkach z dłonią,
#                   BEZ progu pewności (pusta = dłoń ani razu niewykryta)
# model_pewnosc_sr: średnia pewność modelu dla tej litery
WORDS_FIELDS = ['sesja', 'data_godzina', 'nr_slowa', 'slowo', 'pozycja', 'litera', 'udana',
                'czas_s', 'bledne_litery', 'fps', 'dlon_wykryta_proc', 'limit_s', 'prog']

HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
                    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
                    (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


# ── ROZPOZNAWANIE ─────────────────────────────────────────────
class Recognizer:
    """Model landmarków z aplikacji: MediaPipe -> 82 cechy -> skalowanie -> MLP."""

    def __init__(self, video=True):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
        self._mp = mp

        # Sieć MLP (pjm_landmarks_lopo_final) liczona w numpy – wagi wyeksportowane z modelu
        # Keras do mlp_weights.npz (BatchNorm złożony w skalę i przesunięcie). Wyniki
        # identyczne jak w TensorFlow (sprawdzone na 4140 zdjęciach), a nie trzeba TF.
        self.w = dict(np.load(os.path.join(MODEL_DIR, 'mlp_weights.npz')))

        with open(os.path.join(MODEL_DIR, 'scaler.json'), encoding='utf-8') as f:
            sc = json.load(f)
        self.mean = np.array(sc['mean'], np.float32)
        self.scale = np.array(sc['scale'], np.float32)
        with open(os.path.join(MODEL_DIR, 'pjm_landmarks_lopo_final.json'), encoding='utf-8') as f:
            self.letters = json.load(f)['letters']

        opts = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=os.path.join(MODEL_DIR, 'hand_landmarker.task')),
            num_hands=1,
            min_hand_detection_confidence=0.25,
            min_hand_presence_confidence=0.25,
            min_tracking_confidence=0.25,
            running_mode=(mp_vision.RunningMode.VIDEO if video
                          else mp_vision.RunningMode.IMAGE))
        self.detector = mp_vision.HandLandmarker.create_from_options(opts)
        self.video = video
        self._last_ts = 0

    @staticmethod
    def features(lm, fw, fh):
        """Jak detect_hand() w app.py: piksele (x*w, y*h, z*w) względem nadgarstka,
        podzielone przez odległość nadgarstek–podstawa środkowego palca."""
        px = np.array([[p.x * fw, p.y * fh, p.z * fw] for p in lm], dtype=np.float32)
        px -= px[0]
        px /= (np.linalg.norm(px[9]) or 1.0)
        return np.concatenate([px.flatten(), compute_finger_features(px)])

    def predict(self, frame_bgr):
        """Zwraca (landmarki, prawdopodobieństwa) albo (None, None), gdy brak dłoni."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        if self.video:
            ts = max(int(time.monotonic() * 1000), self._last_ts + 1)
            self._last_ts = ts
            res = self.detector.detect_for_video(img, ts)
        else:
            res = self.detector.detect(img)
        if not res.hand_landmarks:
            return None, None
        lm = res.hand_landmarks[0]
        fh, fw = frame_bgr.shape[:2]
        v = (self.features(lm, fw, fh) - self.mean) / self.scale
        return lm, self._infer(v.reshape(1, -1).astype(np.float32))[0]

    def _infer(self, x):
        """Dense+ReLU+BatchNorm x3, potem Dense+softmax (Dropout przy predykcji nie działa)."""
        w = self.w
        for i in range(3):
            x = np.maximum(x @ w[f'd{i}_W'] + w[f'd{i}_b'], 0)
            x = x * w[f'd{i}_bn_scale'] + w[f'd{i}_bn_shift']
        z = x @ w['d3_W'] + w['d3_b']
        z = np.exp(z - z.max(axis=1, keepdims=True))
        return z / z.sum(axis=1, keepdims=True)


class Stabilizer:
    """Jak stabilize_lm() w app.py: litera jest uznana, gdy ta sama klasa
    (z pewnością >= progu) wygra STABLE_FRAMES kolejnych klatek."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.cand, self.n = '', 0

    def update(self, cand):
        if cand == self.cand:
            self.n += 1
        else:
            self.cand, self.n = cand, 1
        return cand if cand and self.n >= STABLE_FRAMES else ''


# ── RYSOWANIE ─────────────────────────────────────────────────
@lru_cache(maxsize=256)
def text_image(text, size, color_bgr, bold=False):
    """Napis jako obraz BGRA (PIL – polskie znaki); cache, bo napisy się powtarzają."""
    try:
        font = ImageFont.truetype(FONT_BOLD if bold else FONT_FILE, size)
    except OSError:
        font = ImageFont.load_default()
    x0, y0, x1, y1 = font.getbbox(text)
    img = Image.new('RGBA', (max(1, x1 - x0 + 2), max(1, y1 - y0 + 2)), (0, 0, 0, 0))
    b, g, r = color_bgr
    ImageDraw.Draw(img).text((-x0 + 1, -y0 + 1), text, font=font, fill=(r, g, b, 255))
    arr = np.array(img)
    return arr[:, :, [2, 1, 0, 3]]


def put_text(frame, text, pos, size, color=(255, 255, 255), bold=False, anchor='lt'):
    """Wkleja napis; anchor: 'lt' lewy-górny, 'rt' prawy-górny, 'ct' środek-góra."""
    t = text_image(text, size, tuple(color), bold)
    h, w = t.shape[:2]
    x, y = pos
    if anchor == 'rt':
        x -= w
    elif anchor == 'ct':
        x -= w // 2
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x0 >= x1 or y0 >= y1:
        return w
    t = t[y0 - y:y1 - y, x0 - x:x1 - x]
    alpha = t[:, :, 3:4].astype(np.float32) / 255
    roi = frame[y0:y1, x0:x1]
    roi[:] = (roi * (1 - alpha) + t[:, :, :3] * alpha).astype(np.uint8)
    return w


def draw_text_for_picker(frame, text, pos, size, color_bgr):
    put_text(frame, text, pos, size, color_bgr)


def draw_skeleton(frame, lm):
    h, w = frame.shape[:2]
    pts = [(int(p.x * w), int(p.y * h)) for p in lm]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (230, 230, 230), 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(frame, p, 4, (90, 200, 90), -1, cv2.LINE_AA)


def dark_bar(frame, y0, y1):
    frame[y0:y1] = (frame[y0:y1] * 0.25).astype(np.uint8)


GREEN, RED, ORANGE, GREY, WHITE = (90, 200, 90), (80, 80, 230), (40, 160, 245), (190, 190, 190), (255, 255, 255)


# ── PRZEBIEG TESTU ────────────────────────────────────────────
def build_order(letters, repeats, rng):
    """Losowa kolejność, bez tej samej litery dwa razy pod rząd (gdy się da)."""
    best = None
    for _ in range(200):
        order = [l for l in letters for _ in range(repeats)]
        rng.shuffle(order)
        if all(a != b for a, b in zip(order, order[1:])):
            return order
        best = order
    return best


def append_csv(path, fields, rows):
    os.makedirs(RESULT_DIR, exist_ok=True)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, encoding='utf-8') as f:
            header = f.readline().strip().split(',')
        if header != fields:                 # plik ze starszej wersji programu – nie mieszaj kolumn
            stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
            os.replace(path, path[:-4] + f'_stara_wersja_{stamp}.csv')
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerows(rows)


def pick_camera(cli_index):
    if cli_index is not None:
        return cli_index
    print('Szukam kamer...')
    cams = find_cameras()
    if not cams:
        print('Nie znaleziono żadnej kamery. Podłącz kamerę i uruchom program ponownie.')
        sys.exit(1)
    if len(cams) == 1:
        print(f'Kamera: {cams[0][1]}')
        return cams[0][0]
    print('Znalezione kamery: ' + ', '.join(d for _, d in cams))
    print('Wybierz strzałkami i zatwierdź ENTER.')
    return select_camera_visually(cams, draw_text=draw_text_for_picker)


def palm_size(lm, w, h):
    """Wielkość dłoni: odległość nadgarstek – podstawa środkowego palca [% wysokości obrazu]."""
    return 100 * float(np.hypot((lm[9].x - lm[0].x) * w, (lm[9].y - lm[0].y) * h)) / h


def word_letters(word):
    """Litery do ułożenia (odstępy w zdaniu są pomijane)."""
    return [c for c in word if c != ' ']


def now_str():
    return datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def main():
    ap = argparse.ArgumentParser(description='Test rozpoznawania liter PJM na żywo')
    ap.add_argument('--kamera', type=int, default=None, help='indeks kamery (pomija wybór)')
    ap.add_argument('--sprawdz', action='store_true',
                    help='tylko sprawdź, czy model i MediaPipe się ładują (bez kamery)')
    args = ap.parse_args()
    if args.sprawdz:
        t = time.perf_counter()
        rec = Recognizer(video=False)
        lm, _ = rec.predict(np.zeros((720, 1280, 3), np.uint8))
        p = rec._infer(np.zeros((1, 82), np.float32))[0]
        rec.detector.close()
        print(f'OK: model ({len(rec.letters)} liter, suma prawdopodobieństw {p.sum():.3f}), '
              f'MediaPipe (pusta klatka -> dłoń: {lm is not None}), '
              f'czcionka: {os.path.exists(FONT_FILE)}, wyniki: {RESULT_DIR}, '
              f'czas ładowania {time.perf_counter() - t:.1f} s')
        return

    print('Ładuję model...')
    rec = Recognizer(video=True)
    for word in WORDS:
        bad = [c for c in word if c != ' ' and c not in rec.letters]
        if bad:
            sys.exit(f'Słowo {word} zawiera litery spoza modelu: {bad}')
    cam_index = pick_camera(args.kamera)
    cap = open_camera(cam_index)
    if not cap.isOpened():
        print(f'Nie udało się otworzyć kamery {cam_index}.')
        sys.exit(1)

    session = datetime.datetime.now().strftime('%Y%m%d-%H%M%S') + '-' + os.urandom(2).hex()
    rng = random.Random()
    n_let = len(rec.letters)

    def add_rounds(order, k):
        """Dokłada k rund: każda to 16 liter w losowej kolejności,
        bez tej samej litery na styku rund."""
        for _ in range(k):
            r = build_order(rec.letters, 1, rng)
            while order and r[0] == order[-1]:
                r = build_order(rec.letters, 1, rng)
            order += r
        return order

    order = add_rounds([], len(ROUNDS))
    total = len(order)
    def round_cond(i):                          # (odległość, światło) próby nr i (od 0);
        return ROUNDS[i // n_let] if i < total else WORDS_COND   # i == total: część 2
    cond_of = lambda i: round_cond(i)[0]
    light_of = lambda i: round_cond(i)[1]
    zm_t0, zm_ema, zm_ok = 0.0, None, False      # ekran odległości: start, wygładzona wielkość dłoni, cel
    size_close = {}                              # wielkość dłoni w próbach „blisko” (odniesienie)
    stab = Stabilizer()

    # Stany: 'CZEKA' / 'TRWA'            – część 1, pojedyncze litery
    #        'ZMIANA'                     – przed każdą rundą: ustawienie odległości / światła
    #        'SLOWO_CZEKA' / 'SLOWO'      – część 2, słowa
    #        'KONIEC'
    state = 'ZMIANA'        # zaczynamy od ustawienia odległości „blisko”
    idx = 0                 # numer bieżącej próby części 1 (0..total)
    pending = None          # wynik ostatniej próby – zapisywany przy starcie następnej
    last_msg = None         # (tekst, kolor) – komunikat o ostatniej próbie / słowie
    saved = correct = words_saved = 0
    t0 = frames = hand_frames = 0
    bright_sum = 0.0
    size_sum, size_n = 0.0, 0
    votes = {}              # litera -> [liczba klatek, suma pewności] (bez progu)

    # część 2
    w_idx = 0               # numer bieżącego słowa
    pos = 0                 # pozycja litery w słowie
    status = []             # 'ok' / 'fail' dla ukończonych liter słowa
    word_rows = []          # wiersze liter bieżącego słowa (zapis po ukończeniu słowa)
    wrong = []              # błędne litery pokazane przy bieżącej literze
    prev_result = ''
    word_t0 = 0.0

    def flush():
        nonlocal pending, saved, correct
        if pending is not None:
            append_csv(RESULT_FILE, CSV_FIELDS, [pending])
            saved += 1
            correct += int(pending['poprawna'])
            pending = None

    def start_letter_clock():
        nonlocal t0, frames, hand_frames, wrong, prev_result, bright_sum, votes, size_sum, size_n
        stab.reset()
        t0, frames, hand_frames = time.perf_counter(), 0, 0
        wrong, prev_result = [], ''
        bright_sum, votes = 0.0, {}
        size_sum, size_n = 0.0, 0

    def start_word():
        nonlocal pos, status, word_rows, word_t0, state
        pos, status, word_rows = 0, [], []
        start_letter_clock()
        word_t0 = t0
        state = 'SLOWO'

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1280, 720)
    zm_t0 = time.perf_counter()
    print(f'Gotowe. Część 1: {total} prób, część 2: słowa {", ".join(WORDS)}.')
    print(f'Wyniki: {RESULT_FILE} i {WORDS_FILE}')

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print('Brak obrazu z kamery.')
                break
            frame = cv2.flip(frame, 1)           # lustro – jak w aplikacji
            H, W = frame.shape[:2]

            lm, probs = (None, None) if state == 'KONIEC' else rec.predict(frame)

            brightness = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean()) if state == 'TRWA' else 0.0
            hand_size = palm_size(lm, W, H) if lm is not None else None
            result, conf = '', 0.0
            if state in ('TRWA', 'SLOWO'):
                frames += 1
                bright_sum += brightness
                if lm is None:
                    stab.reset()                 # jak reset_lm() w app.py
                else:
                    hand_frames += 1
                    i = int(probs.argmax())
                    conf = float(probs[i])
                    size_sum += hand_size
                    size_n += 1
                    v = votes.setdefault(rec.letters[i], [0, 0.0])
                    v[0] += 1
                    v[1] += conf
                    result = stab.update(rec.letters[i] if conf >= CONF_THRESHOLD else '')

            # ── część 1: pojedyncza próba ──
            if state == 'TRWA':
                elapsed = time.perf_counter() - t0
                if result or elapsed >= TIME_LIMIT:
                    target = order[idx]
                    got = result or 'brak'
                    top = max(votes, key=lambda k: votes[k][0]) if votes else ''
                    bright = bright_sum / max(frames, 1)
                    pending = {
                        'sesja': session, 'data_godzina': now_str(), 'proba': idx + 1,
                        'litera_oczekiwana': target, 'litera_rozpoznana': got,
                        'poprawna': int(got == target),
                        'pewnosc': f'{conf:.4f}' if result else '',
                        'czas_s': f'{elapsed:.2f}',
                        'fps': f'{frames / max(elapsed, 1e-6):.1f}',
                        'dlon_wykryta_proc': f'{100 * hand_frames / max(frames, 1):.0f}',
                        'limit_s': TIME_LIMIT, 'prog': CONF_THRESHOLD,
                        'runda': idx // n_let + 1,
                        'warunki': cond_of(idx),
                        'swiatlo': light_of(idx),
                        'wielkosc_dloni': f'{size_sum / size_n:.1f}' if size_n else '',
                        'jasnosc': f'{bright:.0f}',
                        'model_litera': top,
                        'model_pewnosc_sr': f'{votes[top][1] / votes[top][0]:.3f}' if top else '',
                    }
                    if cond_of(idx) == 'blisko' and size_n:
                        size_close[idx] = size_sum / size_n
                    if got == target:
                        last_msg = (f'Próba {idx + 1}: {target} → rozpoznano {got} (dobrze)', GREEN)
                    elif result:
                        last_msg = (f'Próba {idx + 1}: {target} → rozpoznano {got} (źle)', RED)
                    else:
                        last_msg = (f'Próba {idx + 1}: {target} → nie rozpoznano w {TIME_LIMIT:.0f} s', ORANGE)
                    idx += 1
                    state = ('ZMIANA' if round_cond(idx) != round_cond(idx - 1) else
                             'SLOWO_CZEKA' if idx >= total else 'CZEKA')
                    if state == 'ZMIANA':
                        zm_t0, zm_ema, zm_ok = time.perf_counter(), None, False

            # ── część 2: litera w słowie ──
            elif state == 'SLOWO':
                word = WORDS[w_idx]
                seq = word_letters(word)
                target = seq[pos]
                prev_target = seq[pos - 1] if pos else ''
                now = time.perf_counter()
                done = None
                if result and result != prev_result:          # nowa stabilna litera
                    if result == target:
                        done = 'ok'
                    elif result != prev_target:               # poprzednia litera jeszcze trzymana – nie błąd
                        wrong.append(result)
                prev_result = result
                if done is None and now - t0 >= WORD_LETTER_LIMIT:
                    done = 'fail'
                if done:
                    word_rows.append({
                        'sesja': session, 'data_godzina': now_str(),
                        'nr_slowa': w_idx + 1, 'slowo': word, 'pozycja': pos + 1,
                        'litera': target, 'udana': int(done == 'ok'),
                        'czas_s': f'{now - t0:.2f}', 'bledne_litery': ' '.join(wrong),
                        'fps': f'{frames / max(now - t0, 1e-6):.1f}',
                        'dlon_wykryta_proc': f'{100 * hand_frames / max(frames, 1):.0f}',
                        'limit_s': WORD_LETTER_LIMIT, 'prog': CONF_THRESHOLD,
                    })
                    status.append(done)
                    pos += 1
                    if pos >= len(seq):
                        append_csv(WORDS_FILE, WORDS_FIELDS, word_rows)
                        words_saved += 1
                        n_ok = status.count('ok')
                        last_msg = (f'{word}: {n_ok}/{len(seq)} liter, {now - word_t0:.1f} s',
                                    GREEN if n_ok == len(seq) else ORANGE)
                        w_idx += 1
                        state = 'SLOWO_CZEKA' if w_idx < len(WORDS) else 'KONIEC'
                    else:
                        start_letter_clock()

            # ── rysowanie ──
            if lm is not None:
                draw_skeleton(frame, lm)
            dark_bar(frame, 0, 120)
            dark_bar(frame, H - 90, H)
            hand_txt, hand_col = ('dłoń wykryta', GREEN) if lm is not None else ('brak dłoni w kadrze', ORANGE)

            if state == 'KONIEC':
                dark_bar(frame, 120, H - 90)
                put_text(frame, 'Koniec testu – dziękujemy!', (W // 2, H // 2 - 130), 56, WHITE, True, 'ct')
                put_text(frame, f'Zapisano: {saved + (pending is not None)} prób liter i {words_saved} słów',
                         (W // 2, H // 2 - 40), 34, GREY, anchor='ct')
                put_text(frame, 'Wyniki są w folderze „wynik”.', (W // 2, H // 2 + 10), 34, GREY, anchor='ct')
                put_text(frame, 'Spakuj folder „wynik” do ZIP i wyślij go.', (W // 2, H // 2 + 60), 34, WHITE, anchor='ct')
                if last_msg:
                    put_text(frame, last_msg[0], (W // 2, H // 2 + 120), 30, last_msg[1], anchor='ct')
                put_text(frame, 'Q / Esc – zamknij', (24, H - 62), 30, GREY)

            elif state == 'ZMIANA':
                dark_bar(frame, 120, H - 90)
                cv2.rectangle(frame, (4, 4), (W - 5, H - 5), ORANGE, 8)
                if hand_size is None:
                    zm_ema = None
                else:
                    zm_ema = hand_size if zm_ema is None else 0.85 * zm_ema + 0.15 * hand_size
                rnd = idx // n_let + 1
                dist_change = idx == 0 or cond_of(idx) != cond_of(idx - 1)
                light_change = idx == 0 or light_of(idx) != light_of(idx - 1)
                if not dist_change:
                    zm_ok = True
                elif cond_of(idx) == 'daleko':
                    ref = float(np.mean(list(size_close.values()))) if size_close else CLOSE_MIN
                    zm_ok = zm_ema is not None and zm_ema <= FAR_RATIO * ref
                    goal = f'najwyżej {FAR_RATIO * ref:.0f}%'
                else:
                    zm_ok = zm_ema is not None and zm_ema >= CLOSE_MIN
                    goal = f'co najmniej {CLOSE_MIN}%'
                light_val = (LIGHT_DO[light_of(idx)] if light_change else
                             LIGHT_KEEP[light_of(idx)] + '  (bez zmian)')
                dist_val = (DIST_DO[cond_of(idx)] if dist_change else
                            DIST_KEEP[cond_of(idx)] + '  (bez zmian)')
                put_text(frame, f'Runda {rnd} z {len(ROUNDS)}' if idx < total else
                         'Część 2 – słowo i zdanie', (W // 2, 24), 40, GREY, True, 'ct')
                put_text(frame, hand_txt, (W - 24, 74), 26, hand_col, anchor='rt')
                for k, (label, val, changed) in enumerate((('ŚWIATŁO', light_val, light_change),
                                                           ('ODLEGŁOŚĆ', dist_val, dist_change))):
                    y = 170 + 110 * k
                    put_text(frame, label, (60, y + 10), 34, ORANGE if changed else (110, 110, 110), True)
                    put_text(frame, val, (330, y if changed else y + 10), 50 if changed else 36,
                             WHITE if changed else (110, 110, 110), changed)
                if dist_change:
                    if zm_ema is None:
                        msg = 'Pokaż dłoń do kamery – program zmierzy odległość'
                    else:
                        msg = f'Dłoń: {zm_ema:.0f}% wysokości obrazu   cel: {goal}'
                    put_text(frame, msg, (W // 2, 420), 36, GREEN if zm_ok else ORANGE, True, 'ct')
                wait_left = CHANGE_MIN_WAIT - (time.perf_counter() - zm_t0)
                if wait_left > 0:
                    put_text(frame, f'Ustaw światło i odległość...  ({wait_left:.0f} s)',
                             (24, H - 78), 32, ORANGE, True)
                    hint = 'Q / Esc – zakończ'
                elif zm_ok:
                    put_text(frame, 'Gotowe? Naciśnij SPACJĘ', (24, H - 78), 32, GREEN, True)
                    hint = ('R – powtórz poprzednią próbę    ' if pending else '') + 'Q / Esc – zakończ'
                else:
                    put_text(frame, 'Ustaw odległość, aż napis będzie zielony', (24, H - 78), 32, ORANGE, True)
                    hint = ('P – nie da się, kontynuuj mimo to    ' +
                            ('R – powtórz poprzednią próbę    ' if pending else '') + 'Q / Esc – zakończ')
                put_text(frame, hint, (24, H - 36), 24, GREY)

            elif state in ('CZEKA', 'TRWA'):
                put_text(frame, 'Pokaż literę:', (24, 40), 34, GREY)
                put_text(frame, order[idx], (250, 8), 96, WHITE, True)
                put_text(frame, f'Część 1 · próba {idx + 1} / {total}', (W - 24, 18), 32, GREY, anchor='rt')
                put_text(frame, hand_txt, (W - 24, 66), 28, hand_col, anchor='rt')
                if state == 'CZEKA':
                    put_text(frame, 'Ułóż dłoń i naciśnij SPACJĘ', (24, H - 78), 32, WHITE, True)
                    hint = 'R – powtórz poprzednią próbę    Q / Esc – zakończ' if pending else 'Q / Esc – zakończ'
                    put_text(frame, hint, (24, H - 36), 24, GREY)
                    if last_msg:
                        put_text(frame, last_msg[0], (W - 24, H - 66), 28, last_msg[1], anchor='rt')
                else:
                    left = max(0.0, TIME_LIMIT - (time.perf_counter() - t0))
                    put_text(frame, f'Rozpoznawanie... {left:4.1f} s', (24, H - 78), 32, WHITE, True)
                    put_text(frame, 'Trzymaj dłoń nieruchomo    R – przerwij próbę', (24, H - 36), 24, GREY)
                    cv2.rectangle(frame, (24, H - 92), (24 + int((W - 48) * left / TIME_LIMIT), H - 86),
                                  (200, 200, 200), -1)

            elif state == 'SLOWO_CZEKA':
                word = WORDS[w_idx]
                put_text(frame, 'Część 2 – słowo i zdanie', (24, 14), 34, GREY)
                put_text(frame, f'{w_idx + 1} / {len(WORDS)}:  {word}', (24, 56), 48, WHITE, True)
                put_text(frame, hand_txt, (W - 24, 66), 28, hand_col, anchor='rt')
                if w_idx == 0:
                    dark_bar(frame, 160, 380)
                    for k, line in enumerate([
                            'Zostań blisko kamery, przy jasnym świetle.',
                            'Ułóż kolejne litery, jedna po drugiej (odstępy są pomijane).',
                            'Program sam przejdzie dalej, gdy rozpozna właściwą literę.',
                            f'Na każdą literę jest {WORD_LETTER_LIMIT:.0f} s – potem przechodzi dalej.']):
                        put_text(frame, line, (W // 2, 180 + 48 * k), 32, WHITE, anchor='ct')
                put_text(frame, 'Naciśnij SPACJĘ, aby zacząć', (24, H - 78), 32, WHITE, True)
                hint = ('R – powtórz ostatnią próbę liter    Q / Esc – zakończ'
                        if w_idx == 0 and pending else 'Q / Esc – zakończ')
                put_text(frame, hint, (24, H - 36), 24, GREY)
                if last_msg:
                    put_text(frame, last_msg[0], (W - 24, H - 66), 28, last_msg[1], anchor='rt')

            else:  # SLOWO
                word = WORDS[w_idx]
                seq = word_letters(word)
                dark_bar(frame, 120, 140)
                put_text(frame, f'Część 2 · {w_idx + 1} / {len(WORDS)} – ułóż:', (24, 8), 26, GREY)
                put_text(frame, hand_txt, (W - 24, 8), 26, hand_col, anchor='rt')
                size = int(min(72, (W - 48) / (0.9 * len(word))))
                x, k = 24, 0
                for ch in word:
                    if ch == ' ':
                        x += int(0.6 * size)
                        continue
                    if k < pos:
                        col = GREEN if status[k] == 'ok' else RED
                    elif k == pos:
                        col = WHITE
                    else:
                        col = (110, 110, 110)
                    cw = put_text(frame, ch, (x, 46), size, col, k <= pos)
                    if k == pos:
                        cv2.rectangle(frame, (x, 46 + size + 6), (x + cw, 46 + size + 11), WHITE, -1)
                    x += cw + int(0.2 * size)
                    k += 1
                left = max(0.0, WORD_LETTER_LIMIT - (time.perf_counter() - t0))
                xs = 24 + put_text(frame, 'Rozpoznaję: ', (24, H - 80), 32, GREY)
                put_text(frame, result or '–', (xs, H - 86), 44, WHITE, True)
                put_text(frame, f'litera {seq[pos]}: zostało {left:3.1f} s', (W - 24, H - 78), 32, WHITE, anchor='rt')
                put_text(frame, 'R – zacznij słowo od nowa    Q / Esc – zakończ', (24, H - 32), 22, GREY)
                cv2.rectangle(frame, (24, H - 92), (24 + int((W - 48) * left / WORD_LETTER_LIMIT), H - 86),
                              (200, 200, 200), -1)

            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q'), 27):
                if state == 'TRWA':
                    print('Przerwana próba nie została zapisana.')
                elif state == 'SLOWO':
                    print(f'Niedokończone słowo {WORDS[w_idx]} nie zostało zapisane.')
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break

            if key == 32:                                         # SPACJA
                if state == 'CZEKA':
                    flush()
                    start_letter_clock()
                    state = 'TRWA'
                    last_msg = None
                elif state == 'ZMIANA' and zm_ok and time.perf_counter() - zm_t0 >= CHANGE_MIN_WAIT:
                    flush()
                    state = 'CZEKA' if idx < total else 'SLOWO_CZEKA'
                    last_msg = ((f'Runda {idx // n_let + 1}: ' if idx < total else 'Część 2: ') +
                                f'{cond_of(idx)}, {LIGHT_LABEL[light_of(idx)]}', GREY)
                elif state == 'SLOWO_CZEKA':
                    flush()
                    start_word()
                    last_msg = None
            elif key in (ord('p'), ord('P')) and state == 'ZMIANA' \
                    and time.perf_counter() - zm_t0 >= CHANGE_MIN_WAIT:
                flush()                                           # cel odległości nieosiągnięty
                state = 'CZEKA' if idx < total else 'SLOWO_CZEKA'
                where = f'Runda {idx // n_let + 1}' if idx < total else 'Część 2'
                last_msg = (f'{where}: {cond_of(idx)} – bez osiągnięcia celu odległości', ORANGE)
                print(f'Uwaga: {where.lower()} bez osiągnięcia celu odległości (klawisz P).')
            elif key in (ord('r'), ord('R')) and not (state == 'ZMIANA'
                                                      and time.perf_counter() - zm_t0 < CHANGE_MIN_WAIT):
                if state == 'TRWA':                               # przerwij bieżącą próbę
                    state = 'CZEKA'
                    last_msg = (f'Próba {idx + 1} przerwana – nie zapisano', GREY)
                elif state == 'SLOWO':                            # słowo od nowa
                    state = 'SLOWO_CZEKA'
                    last_msg = (f'Słowo {WORDS[w_idx]} przerwane – zacznij od nowa', GREY)
                elif (state in ('CZEKA', 'ZMIANA') or (state == 'SLOWO_CZEKA' and w_idx == 0)) \
                        and pending is not None:
                    pending = None                                # unieważnij poprzednią próbę
                    size_close.pop(idx - 1, None)
                    state = 'CZEKA'
                    idx -= 1
                    last_msg = (f'Próba {idx + 1} unieważniona – powtórz ją', GREY)
    finally:
        flush()
        rec.detector.close()
        cap.release()
        cv2.destroyAllWindows()
        print(f'Zapisano prób liter: {saved} (poprawnie: {correct}), słów: {words_saved}.')
        print(f'Pliki: {RESULT_FILE}, {WORDS_FILE}')


if __name__ == '__main__':
    main()
