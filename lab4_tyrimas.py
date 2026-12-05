import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

RANDOM_STATE = 42


# ==============================================================================
# 1. DUOMENŲ PARUOŠIMAS
# ==============================================================================
# Prieš dalijimą taikomi tik taisyklėmis pagrįsti, kiekvieno objekto atskirai atliekami
# veiksmai (jokia statistika iš visos aibės nemokoma):
#   - V01 'value=' priešdėlio pašalinimas ir konvertavimas į skaičius,
#   - neskaitinių žymių ('?', 'unknown', 'error', 'not_measured') keitimas trūkstama reikšme,
#   - aiškių įvedimo klaidų keitimas trūkstama reikšme,
#   - dublikatų šalinimas.
# Trūkstamų reikšmių užpildymas ir normavimas bus daromi tik pipeline viduje (po dalijimo).

MAX_SIG_DIGITS = 5   # visos teisingos failo reikšmės užrašytos ne daugiau kaip 5 reikšminiais skaitmenimis


def significant_digits(s):
    """Reikšminių skaitmenų skaičius tekstiniame skaičiaus užraše (pvz., '-0.0012345' -> 5)."""
    if not isinstance(s, str):
        return 0
    mantissa = s.strip().lower().split('e')[0].lstrip('+-').replace('.', '').lstrip('0')
    return len(mantissa)


def load_and_clean(csv_path='A28.csv', out_path='exports/duomenys/A28_cleaned.csv'):
    """
    Nuskaito A28.csv ir sutvarko duomenų kokybės problemas prieš dalijimą:
      1. V01 reikšmės be 'value=' priešdėlio, visi požymiai konvertuojami į skaičius;
         neskaitinės žymės (pvz., V12 '?', 'unknown') tampa NaN.
      2. Įvedimo klaidos: reikšmės, užrašytos daugiau nei 5 reikšminiais skaitmenimis.
         Jos yra atsitiktinio ženklo ir prieštarauja beveik identiškiems trejeto požymiams
         (pvz., V21 ≈ ±70, kai V19 ir V20 ≈ 1,5), todėl jų atkurti negalima – keičiamos NaN.
      3. Pašalinami pilni dublikatai (po valymo, kad dublikatais būtų laikomi ir objektai,
         kurie skyrėsi tik klaidinga reikšme).
    Objekto ID – eilutės numeris originaliame faile (DataFrame indeksas).
    Visi požymiai ir visos klasės paliekami; NaN neužpildomi (tai daroma pipeline viduje).
    Išvalyta aibė su ID stulpeliu išsaugoma out_path.
    Grąžina (X, y, pašalintų dublikatų skaičius).
    """
    raw = pd.read_csv(csv_path, dtype=str)
    feature_cols = [c for c in raw.columns if c != 'class']
    raw['V01'] = raw['V01'].str.replace('value=', '', regex=False)

    X = raw[feature_cols].apply(pd.to_numeric, errors='coerce')
    y = raw['class']

    rows = []
    for c in feature_cols:
        s = raw[c]
        missing = s.isna()
        non_numeric = X[c].isna() & ~missing
        input_error = X[c].notna() & (s.map(significant_digits) > MAX_SIG_DIGITS)
        X.loc[input_error, c] = np.nan
        if missing.any() or non_numeric.any() or input_error.any():
            rows.append({'požymis': c,
                         'trūksta faile': int(missing.sum()),
                         'neskaitinės žymės': int(non_numeric.sum()),
                         'žymių reikšmės': ', '.join(sorted(s[non_numeric].unique())),
                         'įvedimo klaidos': int(input_error.sum())})

    print(f"Objektų: {len(X)}, požymių: {len(feature_cols)}, klasių: {y.nunique()}")
    print("Trūkstamos reikšmės, neskaitinės žymės ir įvedimo klaidos (keičiamos NaN):")
    print(pd.DataFrame(rows).to_string(index=False))

    dup = pd.concat([X, y], axis=1).duplicated(keep='first')
    X, y = X[~dup], y[~dup]
    n_dup = int(dup.sum())
    print(f"Dublikatai: {n_dup} (pašalinti, paliktas pirmas egzempliorius)")
    print(f"Po valymo: {len(X)} objektų, {int(X.isna().any(axis=1).sum())} objektų su NaN, "
          f"{int(X.isna().sum().sum())} NaN reikšmių")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    pd.concat([X, y], axis=1).rename_axis('ID').to_csv(out_path)
    print(f"Išvalyta aibė išsaugota: {out_path}")
    return X, y, n_dup


def describe_data(X, y, n_dup, outlier_k=3.0, out_path='exports/duomenys/duomenu_aprasas.csv'):
    """
    Vienas duomenų aprašo CSV (rodiklis – reikšmė):
      - požymių ir objektų skaičius,
      - klasių skaičius, kiekvienos klasės dažnis ir dalis,
      - balansas: disbalanso santykis imb = M / m ir mažumos klasės dalis m / M · 100 %
        (M ir m – daugumos ir mažumos klasės objektų skaičius),
      - išskirtys: reikšmės už [Q1 - k·IQR, Q3 + k·IQR] ribų (k = 3) ir objektai su bent viena,
      - pašalintų dublikatų skaičius.
    Išskirtys nešalinamos ir nekarpomos: didžiausios reikšmės (V25, V28, V37, V40, V41) kartu
    pasireiškia tuose pačiuose objektuose, todėl laikomos tikrais retais objektais.
    """
    counts = y.value_counts().sort_index()
    M, m = counts.max(), counts.min()

    q1, q3 = X.quantile(0.25), X.quantile(0.75)
    iqr = q3 - q1
    cells = X.lt(q1 - outlier_k * iqr) | X.gt(q3 + outlier_k * iqr)

    rows = [('požymių', X.shape[1]),
            ('objektų (po valymo)', len(X)),
            ('klasių', len(counts))]
    for cls, n in counts.items():
        rows.append((f'{cls} objektų', int(n)))
        rows.append((f'{cls} dalis %', round(100 * n / len(y), 2)))
    rows += [('disbalanso santykis imb = M/m', round(M / m, 3)),
             ('mažumos klasės dalis m/M %', round(100 * m / M, 2)),
             ('balansas', 'subalansuota' if M == m else 'nesubalansuota'),
             (f'išskirtinių reikšmių (k={outlier_k}·IQR)', int(cells.sum().sum())),
             ('objektų su bent viena išskirtimi', int(cells.any(axis=1).sum())),
             ('pašalintų dublikatų', n_dup)]

    tab = pd.DataFrame(rows, columns=['rodiklis', 'reikšmė'])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tab.to_csv(out_path, index=False)
    print(tab.to_string(index=False))
    return tab


# ==============================================================================
# 2. METODIKA
# ==============================================================================
def split_data(X, y, test_size=0.2, n_splits=5, out_dir='exports/metodika'):
    """
    Vienodas visai grupei imčių padalijimas:
      1. Stratifikuotas 80/20 dalijimas į mokymo ir testavimo aibes. Testavimo aibė išlaiko
         originalias klasių proporcijas ir naudojama tik vieną kartą – galutiniam modeliui.
      2. Mokymo aibė dalijama į 5 stratifikuotas CV dalis (StratifiedKFold, shuffle=True).
         Tas pats cv objektas naudojamas visiems klasifikatoriams ir parametrų deriniams:
         su fiksuota sėkla jis kiekvieną kartą duoda tas pačias dalis.
    Išsaugo:
      - imciu_indeksai.csv: kiekvieno objekto ID (eilutė A28.csv), aibė ir CV dalis,
        kurioje jis validuojamas (testavimo objektams tuščia) – padalijimui atkurti,
      - imciu_proporcijos.csv: objektų skaičius ir klasių dalys visoje, mokymo, testavimo
        aibėje ir kiekvienos CV iteracijos mokymo / validavimo dalyje.
    Grąžina (X_train, X_test, y_train, y_test, cv).
    """
    os.makedirs(out_dir, exist_ok=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    idx = pd.DataFrame({'aibė': 'testavimo', 'CV dalis': pd.NA}, index=X.index)
    idx['CV dalis'] = idx['CV dalis'].astype('Int64')
    idx.loc[X_train.index, 'aibė'] = 'mokymo'
    parts = [('visa', y), ('mokymo', y_train), ('testavimo', y_test)]
    for k, (tr, va) in enumerate(cv.split(X_train, y_train), start=1):
        idx.loc[X_train.index[va], 'CV dalis'] = k
        parts += [(f'CV {k} mokymo', y_train.iloc[tr]), (f'CV {k} validavimo', y_train.iloc[va])]
    idx.rename_axis('ID').to_csv(f"{out_dir}/imciu_indeksai.csv")

    rows = []
    for name, labels in parts:
        row = {'imtis': name, 'objektų': len(labels)}
        row.update({f'{cls} %': round(100 * n / len(labels), 2)
                    for cls, n in labels.value_counts().sort_index().items()})
        rows.append(row)
    prop = pd.DataFrame(rows)
    prop.to_csv(f"{out_dir}/imciu_proporcijos.csv", index=False)
    print(prop.to_string(index=False))
    return X_train, X_test, y_train, y_test, cv


def build_pipeline(clf, scale=True):
    """
    Pirminio apdorojimo ir klasifikatoriaus grandinė:
      1. SimpleImputer(strategy='median') – trūkstamos reikšmės pildomos požymio mediana,
         klasių žymės nenaudojamos;
      2. RobustScaler – (x - mediana) / IQR, atsparus išskirtims; praleidžiamas, kai
         scale=False (medžių metodams normavimas nebūtinas);
      3. klasifikatorius clf.
    Grandinė perduodama GridSearchCV / cross_validate kaip vienas modelis, todėl medianos ir
    IQR mokomi tik kiekvienos CV iteracijos mokymo dalyje (o galutiniam modeliui – visoje
    mokymo aibėje), o validavimo / testavimo duomenims taikoma ta pati išmokta transformacija.
    GridSearchCV kiekvienam deriniui ir iteracijai grandinę klonuoja (naujas neišmokytas objektas).
    Klasifikatoriaus parametrai GridSearchCV tinklelyje nurodomi su priešdėliu 'clf__',
    pvz. {'clf__n_neighbors': [1, 3, 5]}.
    """
    steps = [('impute', SimpleImputer(strategy='median'))]
    if scale:
        steps.append(('scale', RobustScaler()))
    steps.append(('clf', clf))
    return Pipeline(steps)


def make_pipelines():
    """
    Grupės klasifikatorių grandinės su numatytaisiais parametrais
    (raktas – eksporto aplanko pavadinimas 3 skyriuje):
      - knn: RobustScaler būtinas, nes atstumai priklauso nuo mastelio,
      - naive_bayes: RobustScaler paliekamas, kad grandinės būtų vienodos,
      - forest_ri: be normavimo (skaidymai pagal vieną požymį nuo mastelio nepriklauso).
    """
    return {
        'knn': build_pipeline(KNeighborsClassifier()),
        'naive_bayes': build_pipeline(GaussianNB()),
        'forest_ri': build_pipeline(RandomForestClassifier(random_state=RANDOM_STATE), scale=False),
    }


# ==============================================================================
# 3. INDIVIDUALUS KLASIFIKATORIAUS TYRIMAS
# ==============================================================================
# Parametrų paieškos tinkleliai (raktai su 'clf__' priešdėliu – grandinės žingsnis 'clf').
# Numatytieji kNN parametrai (k=5, uniform, minkowski p=2 = euclidean) patenka į tinklelį.
KNN_PARAM_GRID = {
    'clf__n_neighbors': list(range(1, 52, 2)),      # 1, 3, ..., 51 (≈ √n CV mokymo daliai)
    'clf__weights': ['uniform', 'distance'],
    'clf__metric': ['euclidean', 'manhattan'],
}


def select_best_index(cv_results):
    """
    GridSearchCV refit taisyklė (pagrindinis matas – macro-F1):
      1. randamas derinys su didžiausiu CV vidurkiu;
      2. kandidatai – deriniai, kurių vidurkis nuo jo skiriasi mažiau nei jo SD;
      3. iš kandidatų renkamas mažiausio SD derinys (lygybės atveju – didesnio vidurkio).
    Grąžina pasirinkto derinio indeksą cv_results_ lentelėje.
    """
    mean = np.asarray(cv_results['mean_test_score'])
    std = np.asarray(cv_results['std_test_score'])
    top = int(np.argmax(mean))
    cand = np.flatnonzero(mean > mean[top] - std[top])
    return int(cand[np.lexsort((-mean[cand], std[cand]))[0]])


def tune_classifier(pipeline, param_grid, X_train, y_train, cv, out_dir):
    """
    Parametrų parinkimas 5 dalių stratifikuota CV (tas pats cv objektas visiems deriniams)
    pagal pagrindinį matą macro-F1. GridSearchCV kiekvienam deriniui ir iteracijai klonuoja
    visą grandinę, todėl užpildymas, normavimas ir klasifikatorius mokomi tik iteracijos
    mokymo dalyje. Geriausias derinys parenkamas select_best_index taisykle ir iš naujo
    išmokomas visoje mokymo aibėje.
    Išsaugo:
      - cv_deriniai.csv: visi deriniai su CV macro-F1 vidurkiu ir SD, vieta pagal vidurkį
        ir pasirinkto derinio žyme,
      - geriausias_derinys.csv: pasirinkto derinio parametrai ir CV macro-F1 vidurkis ir SD.
    Grąžina išmokytą GridSearchCV objektą.
    """
    os.makedirs(out_dir, exist_ok=True)
    search = GridSearchCV(pipeline, param_grid, scoring='f1_macro', cv=cv,
                          refit=select_best_index, n_jobs=-1)
    search.fit(X_train, y_train)
    res = search.cv_results_

    tab = pd.DataFrame(res['params']).rename(columns=lambda c: c.removeprefix('clf__'))
    tab['macro_F1 vid.'] = res['mean_test_score']
    tab['macro_F1 SD'] = res['std_test_score']
    tab['macro_F1 vid. ± SD'] = [f"{a:.4f} ± {b:.4f}"
                                 for a, b in zip(res['mean_test_score'], res['std_test_score'])]
    tab['vieta'] = res['rank_test_score']
    tab['pasirinktas'] = False
    tab.loc[search.best_index_, 'pasirinktas'] = True
    best = tab.loc[[search.best_index_]].drop(columns=['vieta', 'pasirinktas']).round(4)
    tab = tab.round(4).sort_values(['vieta', 'macro_F1 SD'])

    tab.to_csv(f"{out_dir}/cv_deriniai.csv", index=False)
    best.to_csv(f"{out_dir}/geriausias_derinys.csv", index=False)
    print(tab.head(10).to_string(index=False))
    print("Pasirinktas derinys:")
    print(best.to_string(index=False))

    # įspėjimas, jei pasirinkta skaitinė reikšmė yra tinklelio krašte
    for k, v in param_grid.items():
        val = search.best_params_[k]
        if all(isinstance(x, (int, float)) for x in v) and len(v) > 2 and val in (v[0], v[-1]) \
                and val != 1:
            print(f"DĖMESIO: {k} = {val} yra paieškos ribos krašte – praplėskite tinklelį.")
    return search


if __name__ == '__main__':
    pd.set_option('display.width', 200)

    # 1 skyrius
    X, y, n_dup = load_and_clean()
    describe_data(X, y, n_dup)

    # 2 skyrius
    X_train, X_test, y_train, y_test, cv = split_data(X, y)
    pipelines = make_pipelines()

    # 3 skyrius
    knn_search = tune_classifier(pipelines['knn'], KNN_PARAM_GRID, X_train, y_train, cv,
                                 out_dir='exports/individualus_tyrimas/knn')
