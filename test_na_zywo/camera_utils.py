"""Wspólna logika wykrywania i wyboru kamery – używana przez app.py i collect_pjm.py.

Kamera:
  Przy starcie program szuka dostępnych kamer (tylko te, które faktycznie
  dają obraz). Jeśli jest więcej niż jedna, pokazuje żywy podgląd do wyboru,
  z zaznaczoną pierwszą prawdziwą (nie wirtualną) kamerą.
  Można to pominąć podając indeks od razu (--camera N).
"""

import os
import cv2
import numpy as np

# Iriun/DroidCam/epocCam itp. rejestrują się często tylko jako filtr
# DirectShow (nie Media Foundation, domyślny backend OpenCV na Windows),
# więc bez wymuszenia CAP_DSHOW indeksy mogą się nie zgadzać albo
# trafiać na "martwe" urządzenie.
CAM_BACKEND = cv2.CAP_DSHOW if os.name == 'nt' else cv2.CAP_ANY
VIRTUAL_CAM_HINTS = ('iriun', 'droidcam', 'epoccam', 'camo', 'ivcam')


def is_virtual(desc):
    return any(h in desc.lower() for h in VIRTUAL_CAM_HINTS)


def get_camera_names():
    """Prawdziwe nazwy kamer z Windows (przez pygrabber) – best effort.
    Zwraca None, jeśli niedostępne (nie-Windows albo brak pakietu)."""
    if os.name != 'nt':
        return None
    try:
        from pygrabber.dshow_graph import FilterGraph
        return FilterGraph().get_input_devices()
    except Exception:
        return None


def describe_camera(index, names):
    """Nazwa kamery (albo 'kamera N') + podpowiedź, jeśli to kamera wirtualna."""
    if names and index < len(names):
        name = names[index]
    else:
        name = f"kamera {index}"
    lname = name.lower()
    for hint in VIRTUAL_CAM_HINTS:
        if hint in lname:
            return f"{name} (kamera wirtualna – {hint})"
    return name


def probe_camera(index, attempts=5):
    """Otwiera kamerę o danym indeksie i próbuje pobrać z niej klatkę.
    Odrzuca indeksy, które OpenCV widzi, ale nie dają obrazu."""
    cap = cv2.VideoCapture(index, CAM_BACKEND)
    if not cap.isOpened():
        cap.release()
        return None
    frame = None
    for _ in range(attempts):
        ret, f = cap.read()
        if ret and f is not None:
            frame = f
            break
    cap.release()
    return frame


def find_cameras(max_index=5):
    """Zwraca listę (indeks, opis) kamer, które faktycznie dają obraz.
    Gdy Windows podaje listę urządzeń, sprawdzane są tylko one – bez
    zgadywania kolejnych numerów (stąd brak ostrzeżeń DSHOW)."""
    names = get_camera_names()
    if names:
        max_index = len(names) - 1
    found = []
    for i in range(max_index + 1):
        if probe_camera(i) is not None:
            found.append((i, describe_camera(i, names)))
    return found


def open_camera(index):
    """Otwiera kamerę w 1280x720, w miarę możliwości 30 kl./s.
    Wiele kamer przy 1280x720 w domyślnym formacie (YUY2) daje tylko ~10 kl./s,
    a w MJPG – 30. Format trzeba ustawić PRZED rozdzielczością. Jeśli kamera
    nie daje obrazu w MJPG, otwieramy ją ponownie w ustawieniach domyślnych."""
    cap = cv2.VideoCapture(index, CAM_BACKEND)
    if not cap.isOpened():
        return cap
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    ok, frame = cap.read()
    if ok and frame is not None:
        return cap
    cap.release()                                   # MJPG nie działa – ustawienia domyślne
    cap = cv2.VideoCapture(index, CAM_BACKEND)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def _default_draw_text(frame, text, pos, size, color_bgr):
    cv2.putText(frame, text, (pos[0], pos[1] + size),
                cv2.FONT_HERSHEY_SIMPLEX, size / 28, color_bgr, 1)


def _default_index(cams):
    """Pozycja na liście: pierwsza prawdziwa (nie wirtualna) kamera."""
    for pos, (_, desc) in enumerate(cams):
        if not is_virtual(desc):
            return pos
    return 0


# kody strzałek z cv2.waitKeyEx (Windows)
_KEY_NEXT = {2555904, 2621440}             # →, ↓
_KEY_PREV = {2424832, 2490368}             # ←, ↑


def select_camera_visually(cams, draw_text=None, renderer=None, current=None):
    """Żywy podgląd z kamer: strzałki – zmiana kamery (← → mogą zostać przejęte
    przez renderer, np. jako przełącznik trybu liter), ENTER/SPACJA – zatwierdź.
    Zamknięcie okna = kamera zaznaczona na starcie (pierwsza prawdziwa).

    renderer – obiekt z metodami open_window(nazwa) i
               render(frame, cams, pos, default_pos) -> płótno BGR
               (stylowy ekran wyboru, np. ui_layout.CameraPicker).
               Opcjonalnie handle_key(key) -> True, gdy renderer sam obsłużył
               klawisz (np. przełącznik trybu liter).
    draw_text(frame, text, pos, size, color_bgr) – prosty wariant bez renderera.
    current – indeks kamery używanej teraz (powrót do wyboru w trakcie działania):
              zaznaczona na starcie; Esc / zamknięcie okna = zostaje przy niej.
    """
    draw_text = draw_text or _default_draw_text
    window = 'Wybor kamery'
    default_pos = _default_index(cams)
    idxs = [i for i, _ in cams]
    if current in idxs:
        default_pos = idxs.index(current)
    pos = default_pos
    if renderer is not None:
        renderer.open_window(window)
    cap = cv2.VideoCapture(cams[pos][0], CAM_BACKEND)
    try:
        while True:
            idx, desc = cams[pos]
            ret, frame = cap.read()
            if not ret or frame is None:
                frame = None
            if renderer is not None:
                canvas = renderer.render(frame, cams, pos, default_pos)
            else:
                canvas = frame if frame is not None else np.zeros((480, 640, 3), np.uint8)
                h, w = canvas.shape[:2]
                cv2.rectangle(canvas, (0, 0), (w, 40), (15, 15, 15), -1)
                draw_text(canvas, f"[{pos + 1}/{len(cams)}] {idx}: {desc}",
                          (10, 8), 20, (255, 255, 255))
                cv2.rectangle(canvas, (0, h - 34), (w, h), (15, 15, 15), -1)
                draw_text(canvas, "Strzałki - zmień kamerę   ENTER - wybierz",
                          (10, h - 28), 16, (200, 200, 200))
            cv2.imshow(window, canvas)
            key = cv2.waitKeyEx(1)
            if key != -1 and hasattr(renderer, 'handle_key') and renderer.handle_key(key):
                continue
            if key in _KEY_NEXT or key in _KEY_PREV:
                cap.release()
                pos = (pos + (1 if key in _KEY_NEXT else -1)) % len(cams)
                cap = cv2.VideoCapture(cams[pos][0], CAM_BACKEND)
            elif key in (13, 32):
                break
            elif key == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                pos = default_pos
                break
    finally:
        cap.release()
        cv2.destroyWindow(window)
    return cams[pos][0]


def choose_camera(cli_index, draw_text=None, renderer=None, always_show=False):
    """Wybór kamery: --camera N pomija autodetekcję, 1 znaleziona kamera
    jest brana automatycznie (chyba że always_show – np. gdy ekran wyboru
    ma też inne ustawienia), więcej niż 1 -> wybór wizualny."""
    if cli_index is not None:
        return cli_index
    print("\nSzukam dostępnych kamer...")
    cams = find_cameras()
    if not cams:
        print("Błąd: nie znaleziono żadnej kamery!")
        exit(1)
    if len(cams) == 1 and not (always_show and renderer is not None):
        idx, desc = cams[0]
        print(f"Znaleziono 1 kamerę: [{idx}] {desc} – używam jej.")
        return idx
    print("Znalezione kamery:")
    for idx, desc in cams:
        print(f"  [{idx}] {desc}")
    return select_camera_visually(cams, draw_text=draw_text, renderer=renderer)
