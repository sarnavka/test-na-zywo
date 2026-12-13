"""
Analiza wyników testu na żywo (wyniki.csv – pojedyncze litery,
slowa.csv – słowo i zdanie; oba z test_live.py).

Uruchomienie:
  python analiza.py                                  – analizuje folder ./wynik
  python analiza.py wynik_pawel.zip wynik_anna.zip nowa_osoba/
  python analiza.py Pawel=wynik_pawel.zip Anna=wynik_anna.zip Nowa=nowa.zip

Każdy argument to jedna osoba: plik ZIP, folder albo plik CSV (w ZIP-ie
i folderze brane są wszystkie pliki .csv). Etykieta osoby = nazwa przed
„=”, a bez niej nazwa pliku/folderu.

Wyjście (folder ./analiza):
  raport.txt               – trafność, braki, czasy, wyniki per litera, pomyłki
  wyniki_osoby.csv         – tabela per osoba (do pracy / Excela)
  wyniki_litery.csv        – precision / recall / F1 per litera (wszyscy razem)
  macierz_pomylek.png      – wszyscy razem
  macierz_pomylek_<osoba>.png
  warunki_prog.csv         – część 1: trafność bez progu, przyczyny „braków”,
                             blisko / daleko, górne światło / lampka, rundy
  slowa_osoby.csv          – część 2: słowo i zdanie per osoba
"""
import os
import io
import sys
import csv
import zipfile
import argparse

import numpy as np

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

HERE = os.path.dirname(os.path.abspath(__file__))
BRAK = 'brak'


def read_csv_text(text, source):
    rows = list(csv.DictReader(io.StringIO(text)))
    for r in rows:
        r['_zrodlo'] = source
    return rows


def load(arg):
    """Zwraca (etykieta, wiersze liter, wiersze słów) dla jednego argumentu."""
    label, path = (arg.split('=', 1) if '=' in arg and not os.path.exists(arg) else (None, arg))
    if not os.path.exists(path):
        sys.exit(f'Nie ma takiego pliku/folderu: {path}')
    if label is None:
        label = os.path.splitext(os.path.basename(os.path.normpath(path)))[0]
    rows = []
    if os.path.isdir(path):
        for root, _, files in os.walk(path):
            for f in sorted(files):
                if f.lower().endswith('.csv'):
                    p = os.path.join(root, f)
                    with open(p, encoding='utf-8-sig') as fh:
                        rows += read_csv_text(fh.read(), p)
    elif path.lower().endswith('.zip'):
        with zipfile.ZipFile(path) as z:
            for name in sorted(z.namelist()):
                if name.lower().endswith('.csv') and not name.startswith('__MACOSX'):
                    rows += read_csv_text(z.read(name).decode('utf-8-sig'), f'{path}:{name}')
    else:
        with open(path, encoding='utf-8-sig') as fh:
            rows += read_csv_text(fh.read(), path)
    if not rows:
        sys.exit(f'Brak wyników w: {path}')
    words = [r for r in rows if 'slowo' in r]
    letters = [r for r in rows if 'litera_oczekiwana' in r]
    return label, letters, words


def confusion(rows, letters):
    cols = letters + [BRAK]
    cm = np.zeros((len(letters), len(cols)), int)
    for r in rows:
        t, p = r['litera_oczekiwana'], r['litera_rozpoznana']
        if t in letters and p in cols:
            cm[letters.index(t), cols.index(p)] += 1
    return cm, cols


def per_letter(cm, letters):
    """precision: wśród razy, gdy program pokazał literę X, ile było X;
    recall: z prób litery X, ile rozpoznano jako X („brak” = nietrafione)."""
    out = {}
    for i, L in enumerate(letters):
        tp = cm[i, i]
        n = cm[i].sum()
        pred = cm[:, i].sum()
        p = tp / pred if pred else 0.0
        r = tp / n if n else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        out[L] = {'n': int(n), 'precision': p, 'recall': r, 'f1': f,
                  'brak': cm[i, -1] / n if n else 0.0}
    return out


def summary(rows):
    n = len(rows)
    ok = sum(r['litera_rozpoznana'] == r['litera_oczekiwana'] for r in rows)
    brak = sum(r['litera_rozpoznana'] == BRAK for r in rows)
    rec = n - brak
    t_ok = [float(r['czas_s']) for r in rows if r['litera_rozpoznana'] == r['litera_oczekiwana']]
    fps = [float(r['fps']) for r in rows if r.get('fps')]
    return {'n': n, 'poprawne': ok, 'trafnosc': ok / n if n else 0.0,
            'brak': brak / n if n else 0.0,
            'trafnosc_rozpoznanych': ok / rec if rec else 0.0,
            'czas_sr': float(np.mean(t_ok)) if t_ok else float('nan'),
            'czas_med': float(np.median(t_ok)) if t_ok else float('nan'),
            'fps': float(np.mean(fps)) if fps else float('nan'),
            'sesje': len({r['sesja'] for r in rows})}


def pct(a, b):
    return 100 * a / b if b else float('nan')


def threshold_conditions_report(people, out_dir):
    """Wpływ progu 0.98 (model bez progu) i odległości od kamery (blisko / daleko)."""
    L = ['', '', '=== CZĘŚĆ 1: PRÓG PEWNOŚCI, ODLEGŁOŚĆ OD KAMERY I ŚWIATŁO ===',
         'bez progu = litera najczęściej wskazywana przez model w trakcie próby (jak trafność offline);',
         'przyczyny „braku”: próg = model wskazywał właściwą literę, ale z pewnością < progu;',
         '                   inna = model wskazywał inną literę; dłoń = dłoń ani razu niewykryta',
         'odległość: blisko (rundy 1 i 3), daleko (rundy 2 i 4); światło: lampka (rundy 1 i 4),',
         '  gorne (rundy 2 i 3); każda litera 2 razy w każdym warunku, raz w każdej rundzie;',
         '  wielk. dłoni = nadgarstek – podstawa środkowego palca, % wysokości obrazu',
         '  (blisko: co najmniej 15%; daleko: najwyżej 60% wielkości z rund „blisko”;',
         '   zdjęcia treningowe: mediana 16%, 95% powyżej 8%)',
         'r1 = blisko+lampka, r2 = daleko+górne, r3 = blisko+górne, r4 = daleko+lampka', '']
    groups = people + [('RAZEM', [r for _, rows in people for r in rows])]
    if not any('model_litera' in r for _, rows in groups for r in rows):
        return L + ['brak danych (wyniki ze starszej wersji programu)']
    hdr = (f'{"osoba":12s}{"war.":>8}{"prób":>6}{"trafność":>10}{"bez progu":>11}{"brak":>7}'
           f'{"próg":>6}{"inna":>6}{"dłoń":>6}{"wielk. dłoni":>14}{"dłoń wykr.":>12}')
    L += [hdr, '-' * len(hdr)]
    table = []
    for label, rows in groups:
        rows = [r for r in rows if 'model_litera' in r]
        for cond in ('blisko', 'daleko', 'gorne', 'lampka', 'razem', 'r1', 'r2', 'r3', 'r4'):
            if cond == 'razem':
                rs = rows
            elif cond in ('gorne', 'lampka'):
                rs = [r for r in rows if r.get('swiatlo') == cond]
            elif cond.startswith('r'):
                rs = [r for r in rows if r.get('runda') == cond[1]]
            else:
                rs = [r for r in rows if r.get('warunki') == cond]
            if not rs:
                continue
            n = len(rs)
            ok = sum(r['litera_rozpoznana'] == r['litera_oczekiwana'] for r in rs)
            ok_raw = sum(r['model_litera'] == r['litera_oczekiwana'] for r in rs)
            br = [r for r in rs if r['litera_rozpoznana'] == BRAK]
            b_prog = sum(r['model_litera'] == r['litera_oczekiwana'] for r in br)
            b_dlon = sum(r['model_litera'] == '' for r in br)
            b_inna = len(br) - b_prog - b_dlon
            size = np.mean([float(r['wielkosc_dloni']) for r in rs if r.get('wielkosc_dloni')] or [np.nan])
            dl = np.mean([float(r['dlon_wykryta_proc']) for r in rs if r.get('dlon_wykryta_proc')] or [np.nan])
            L.append(f'{label:12s}{cond:>8}{n:>6}{pct(ok, n):>9.1f}%{pct(ok_raw, n):>10.1f}%{pct(len(br), n):>6.1f}%'
                     f'{b_prog:>6}{b_inna:>6}{b_dlon:>6}{size:>13.1f}%{dl:>11.0f}%')
            table.append([label, cond, n] + [f'{v:.1f}'.replace('.', ',') for v in
                         (pct(ok, n), pct(ok_raw, n), pct(len(br), n))] +
                         [b_prog, b_inna, b_dlon, f'{size:.1f}'.replace('.', ','), f'{dl:.0f}'])
        L.append('')
    # ile kosztuje próg – per litera, wszyscy razem
    rows = [r for r in groups[-1][1] if 'model_litera' in r]
    by = {}
    for r in rows:
        by.setdefault(r['litera_oczekiwana'], []).append(r)
    L += ['wpływ progu per litera (wszyscy razem, od największej straty):',
          f'{"litera":8s}{"prób":>6}{"z progiem":>11}{"bez progu":>11}{"strata [pp]":>13}']
    items = []
    for Lt, rs in by.items():
        a = pct(sum(r['litera_rozpoznana'] == Lt for r in rs), len(rs))
        b = pct(sum(r['model_litera'] == Lt for r in rs), len(rs))
        items.append((b - a, Lt, len(rs), a, b))
    for d, Lt, n, a, b in sorted(items, reverse=True):
        L.append(f'{Lt:8s}{n:>6}{a:>10.1f}%{b:>10.1f}%{d:>13.1f}')
    with open(os.path.join(out_dir, 'warunki_prog.csv'), 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f, delimiter=';')
        w.writerow(['osoba', 'warunki', 'prob', 'trafnosc_%', 'trafnosc_bez_progu_%', 'brak_%',
                    'brak_przez_prog', 'brak_inna_litera', 'brak_dlon', 'wielkosc_dloni_%', 'dlon_wykryta_%'])
        w.writerows(table)
    return L


def words_report(people_words, out_dir):
    """Część 2: słowo i zdanie. Jedno podejście = (sesja, słowo)."""
    L = ['', '', '=== CZĘŚĆ 2: SŁOWO I ZDANIE (jak w aplikacji) ===',
         'litera udana = program rozpoznał właściwą literę w limicie czasu;',
         'błędne = inne litery pokazane po drodze (nie licząc poprzedniej litery słowa)', '']
    if not any(rows for _, rows in people_words):
        return L + ['brak wyników (slowa.csv)']
    hdr = f'{"osoba":14s}{"słowo / zdanie":18s}{"liter":>7}{"udane":>7}{"czas [s]":>10}{"s/literę":>10}{"błędne":>8}'
    L += [hdr, '-' * len(hdr)]
    table = []
    all_rows = []
    for label, rows in people_words:
        all_rows += rows
        attempts = {}
        for r in rows:
            attempts.setdefault((r['sesja'], r['nr_slowa'], r['slowo']), []).append(r)
        for (_, _, word), rs in attempts.items():
            n, ok = len(rs), sum(int(r['udana']) for r in rs)
            t = sum(float(r['czas_s']) for r in rs)
            wrong = sum(len(r['bledne_litery'].split()) for r in rs)
            L.append(f'{label:14s}{word:18s}{n:>7}{ok:>7}{t:>10.1f}{t / n:>10.2f}{wrong:>8}')
            table.append([label, word, n, ok, f'{100 * ok / n:.1f}'.replace('.', ','),
                          f'{t:.1f}'.replace('.', ','), f'{t / n:.2f}'.replace('.', ','), wrong])
    by = {}
    for r in all_rows:
        by.setdefault(r['litera'], []).append(r)
    L += ['', 'litery w słowach – wszyscy razem (od najtrudniejszej):',
          f'{"litera":8s}{"prób":>6}{"udane":>8}{"śr. czas udanych":>18}{"błędne po drodze":>18}']
    for Lt, rs in sorted(by.items(), key=lambda kv: (np.mean([int(r['udana']) for r in kv[1]]), kv[0])):
        ok_t = [float(r['czas_s']) for r in rs if r['udana'] == '1']
        wrong = [w for r in rs for w in r['bledne_litery'].split()]
        L.append(f'{Lt:8s}{len(rs):>6}{100 * np.mean([int(r["udana"]) for r in rs]):>7.0f}%'
                 f'{(f"{np.mean(ok_t):.2f}s" if ok_t else "-"):>18}{" ".join(sorted(wrong)) or "-":>18}')
    with open(os.path.join(out_dir, 'slowa_osoby.csv'), 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f, delimiter=';')
        w.writerow(['osoba', 'slowo', 'liter', 'udane', 'udane_%', 'czas_s', 's_na_litere', 'bledne_litery'])
        w.writerows(table)
    return L


def plot_cm(cm, cols, letters, title, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 7.5))
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(norm, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(letters)), letters)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=8,
                        color='white' if norm[i, j] > 0.5 else 'black')
    ax.axvline(len(letters) - 0.5, color='grey', lw=0.8)
    ax.set_xlabel('Litera rozpoznana przez aplikację')
    ax.set_ylabel('Litera pokazana')
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description='Analiza wyników testu na żywo')
    ap.add_argument('wejscie', nargs='*', help='ZIP / folder / CSV (opcjonalnie Etykieta=ścieżka)')
    ap.add_argument('--wyjscie', default=os.path.join(HERE, 'analiza'))
    args = ap.parse_args()
    inputs = args.wejscie or [os.path.join(HERE, 'wynik')]

    loaded = [load(a) for a in inputs]
    people = [(l, lr) for l, lr, _ in loaded]
    people_words = [(l, wr) for l, _, wr in loaded]
    labels = [l for l, _ in people]
    if len(set(labels)) != len(labels):
        sys.exit('Dwie osoby mają tę samą etykietę – użyj formy Etykieta=ścieżka.')
    all_rows = [r for _, rows in people for r in rows]
    if not all_rows:
        sys.exit('Brak wyników części 1 (wyniki.csv).')
    letters = set(r['litera_oczekiwana'] for r in all_rows)
    model_json = os.path.join(HERE, 'models', 'pjm_landmarks_lopo_final.json')
    if os.path.exists(model_json):                 # zawsze pełne 16 liter w macierzy
        import json
        with open(model_json, encoding='utf-8') as f:
            letters |= set(json.load(f)['letters'])
    letters = sorted(letters)
    os.makedirs(args.wyjscie, exist_ok=True)

    L = []
    L.append('Test na żywo – statyczne litery PJM (model landmarków, jak w aplikacji)')
    p0 = all_rows[0]
    L.append(f'Próg pewności: {p0.get("prog")}, limit próby: {p0.get("limit_s")} s, '
             f'liter: {len(letters)}')
    L.append('trafność = poprawne / wszystkie próby („brak” liczy się jako błąd)')
    L.append('trafność rozpoznanych = poprawne / próby, w których pojawiła się jakaś litera')
    L.append('')
    hdr = (f'{"osoba":14s}{"prób":>6}{"popr.":>7}{"trafność":>10}{"brak":>8}'
           f'{"traf. rozp.":>13}{"czas śr.":>10}{"mediana":>9}{"FPS":>7}{"sesji":>7}')
    L += [hdr, '-' * len(hdr)]
    table = []
    for label, rows in people + [('RAZEM', all_rows)]:
        s = summary(rows)
        table.append({'osoba': label, **s})
        L.append(f'{label:14s}{s["n"]:>6}{s["poprawne"]:>7}{s["trafnosc"] * 100:>9.1f}%'
                 f'{s["brak"] * 100:>7.1f}%{s["trafnosc_rozpoznanych"] * 100:>12.1f}%'
                 f'{s["czas_sr"]:>9.2f}s{s["czas_med"]:>8.2f}s{s["fps"]:>7.1f}{s["sesje"]:>7}')
    L.append('czas = od naciśnięcia spacji do rozpoznania (tylko poprawne próby)')

    for label, rows in people + [('RAZEM', all_rows)]:
        cm, cols = confusion(rows, letters)
        pl = per_letter(cm, letters)
        L += ['', f'== {label}: wyniki per litera (od najsłabszej) ==',
              f'{"litera":8s}{"prób":>6}{"precision":>11}{"recall":>9}{"F1":>8}{"brak":>8}']
        for Lt, v in sorted(pl.items(), key=lambda kv: (kv[1]['f1'], kv[0])):
            L.append(f'{Lt:8s}{v["n"]:>6}{v["precision"] * 100:>10.1f}%{v["recall"] * 100:>8.1f}%'
                     f'{v["f1"] * 100:>7.1f}%{v["brak"] * 100:>7.1f}%')
        f1s = [v['f1'] for v in pl.values() if v['n']]
        L.append(f'macro-F1: {np.mean(f1s) * 100:.1f}%' if f1s else 'macro-F1: -')
        pairs = sorted(((cm[i, j], letters[i], cols[j]) for i in range(len(letters))
                        for j in range(len(letters)) if i != j and cm[i, j]), reverse=True)
        L.append('pomyłki (pokazana → rozpoznana): ' +
                 (', '.join(f'{a}→{b}: {n}' for n, a, b in pairs[:12]) or 'brak pomyłek'))
        name = 'macierz_pomylek.png' if label == 'RAZEM' else f'macierz_pomylek_{label}.png'
        plot_cm(cm, cols, letters,
                f'Test na żywo – {"wszystkie osoby" if label == "RAZEM" else label} '
                f'(trafność {summary(rows)["trafnosc"] * 100:.1f}%)',
                os.path.join(args.wyjscie, name))
        if label == 'RAZEM':
            with open(os.path.join(args.wyjscie, 'wyniki_litery.csv'), 'w', newline='',
                      encoding='utf-8-sig') as f:
                w = csv.writer(f, delimiter=';')
                w.writerow(['litera', 'prob', 'precision_%', 'recall_%', 'F1_%', 'brak_%'])
                for Lt, v in pl.items():
                    w.writerow([Lt, v['n']] + [f'{v[k] * 100:.1f}'.replace('.', ',')
                                               for k in ('precision', 'recall', 'f1', 'brak')])

    with open(os.path.join(args.wyjscie, 'wyniki_osoby.csv'), 'w', newline='',
              encoding='utf-8-sig') as f:
        w = csv.writer(f, delimiter=';')
        w.writerow(['osoba', 'prob', 'poprawne', 'trafnosc_%', 'brak_%', 'trafnosc_rozpoznanych_%',
                    'czas_sr_s', 'czas_mediana_s', 'fps', 'sesji'])
        for t in table:
            w.writerow([t['osoba'], t['n'], t['poprawne']] +
                       [f'{t[k] * 100:.1f}'.replace('.', ',') for k in ('trafnosc', 'brak', 'trafnosc_rozpoznanych')] +
                       [f'{t[k]:.2f}'.replace('.', ',') for k in ('czas_sr', 'czas_med')] +
                       [f'{t["fps"]:.1f}'.replace('.', ','), t['sesje']])

    L += threshold_conditions_report(people, args.wyjscie)
    L += words_report(people_words, args.wyjscie)

    txt = '\n'.join(L)
    with open(os.path.join(args.wyjscie, 'raport.txt'), 'w', encoding='utf-8') as f:
        f.write(txt + '\n')
    print(txt)
    print(f'\nZapisano w: {args.wyjscie}')


if __name__ == '__main__':
    main()
