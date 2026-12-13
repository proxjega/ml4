import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectorMixin, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, auc, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_curve, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.utils.validation import validate_data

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

# Pradinės var_smoothing ribos buvo 1e-12..1e-2; kadangi 1e-12 atsidūrė ant krašto, praplėsta iki 1e-15.
NB_PARAM_GRID = {
    'clf__var_smoothing': list(np.logspace(-15, -2, 14)),
}

# Forest-RI (Breimano atsitiktinis miškas: kiekviename mazge skaidymas parenkamas iš atsitiktinio
# požymių poaibio). Numatytieji parametrai (100 medžių, sqrt, max_depth=None, min_samples_leaf=1)
# patenka į tinklelį. 0.3 ir 0.5 – požymių dalis (48 požymiai → 14 ir 24 kiekviename mazge).
# Pradinės n_estimators ribos buvo 100..500; kadangi 500 atsidūrė ant krašto, praplėsta iki 1000.
FOREST_PARAM_GRID = {
    'clf__n_estimators': [100, 300, 500, 1000],
    'clf__max_features': ['sqrt', 'log2', 0.3, 0.5],
    'clf__max_depth': [None, 10, 20],
    'clf__min_samples_leaf': [1, 3, 5],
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
    score_cols = ['macro_F1 vid.', 'macro_F1 SD']
    tab[score_cols] = tab[score_cols].round(4)
    best = tab.loc[[search.best_index_]].drop(columns=['vieta', 'pasirinktas'])
    tab = tab.sort_values(['vieta', 'macro_F1 SD'])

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


# Galutinio modelio vertinimo ir grafikų parametrai.
CLF_NAMES = {'knn': 'kNN', 'naive_bayes': 'Naive Bayes', 'forest_ri': 'Forest-RI'}
CLF_COLORS = {'knn': '#257de0', 'naive_bayes': '#f47230', 'forest_ri': '#00b894'}
BASELINE_COLOR = '#9c9c9c'
CM_CMAP = LinearSegmentedColormap.from_list(
    'mėlyna', ['#ffffff', '#cce3fd', '#84b9f3', '#338ced', '#2370cd', '#0f4a96'])


def _style_axes(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.grid(color='#e6e6e6', linewidth=0.6)
    ax.set_axisbelow(True)


def test_metrics(y_true, y_pred, proba, classes):
    """
    Galutinio modelio kokybė testavimo imtyje. Grąžina dvi lenteles:
      - klasių lentelė (po eilutę kiekvienai klasei ir eilutė „Bendras“): preciziškumas,
        jautrumas, F1, „viena prieš likusias“ ROC-AUC bei PR-AUC (PR-AUC – trapecijų metodu,
        auc(recall, precision)) ir objektų skaičius; „Bendras“ – klasių rodiklių macro vidurkis
        (F1 – macro-F1) ir visų objektų skaičius;
      - bendrų rodiklių lentelė (viena eilutė): tikslumas ir balansuotas tikslumas.
    proba stulpelių tvarka turi atitikti classes (modelio classes_).
    """
    rep = classification_report(y_true, y_pred, labels=classes, output_dict=True, zero_division=0)
    rows = []
    for j, cls in enumerate(classes):
        pos = (np.asarray(y_true) == cls).astype(int)
        prec, rec, _ = precision_recall_curve(pos, proba[:, j])
        rows.append({'klasė': cls,
                     'preciziškumas': rep[cls]['precision'],
                     'jautrumas': rep[cls]['recall'],
                     'F1': rep[cls]['f1-score'],
                     'ROC-AUC': roc_auc_score(pos, proba[:, j]),
                     'PR-AUC': auc(rec, prec),
                     'objektų': int(rep[cls]['support'])})
    per_class = pd.DataFrame(rows)
    macro = {'klasė': 'Bendras',
             **per_class.drop(columns=['klasė', 'objektų']).mean().to_dict(),
             'objektų': len(y_true)}
    per_class = pd.concat([per_class, pd.DataFrame([macro])], ignore_index=True).round(4)
    overall = pd.DataFrame([{'tikslumas': accuracy_score(y_true, y_pred),
                             'balansuotas tikslumas': balanced_accuracy_score(y_true, y_pred)}])
    return per_class, overall.round(4)


def plot_roc_pr(y_true, probas, classes, out_path):
    """
    ROC ir PR kreivės „viena prieš likusias“: viršutinė eilutė – ROC, apatinė – PR, po vieną
    stulpelį kiekvienai klasei. probas – {klasifikatoriaus raktas: predict_proba matrica}.
    Atsitiktinio klasifikatoriaus bazinės linijos: ROC – įstrižainė (AUC = 0,5),
    PR – klasės dalis (≈ 0,33).
    """
    y_true = np.asarray(y_true)
    fig, axes = plt.subplots(2, len(classes), figsize=(4.2 * len(classes), 8.2))
    for j, cls in enumerate(classes):
        pos = (y_true == cls).astype(int)
        ax_roc, ax_pr = axes[0, j], axes[1, j]
        for key, proba in probas.items():
            fpr, tpr, _ = roc_curve(pos, proba[:, j])
            prec, rec, _ = precision_recall_curve(pos, proba[:, j])
            ax_roc.plot(fpr, tpr, color=CLF_COLORS[key], lw=2,
                        label=f"{CLF_NAMES[key]} (AUC = {auc(fpr, tpr):.4f})")
            ax_pr.plot(rec, prec, color=CLF_COLORS[key], lw=2,
                       label=f"{CLF_NAMES[key]} (AUC = {auc(rec, prec):.4f})")
        ax_roc.plot([0, 1], [0, 1], ls='--', lw=1, color=BASELINE_COLOR, label='atsitiktinis (0,5)')
        ax_pr.axhline(pos.mean(), ls='--', lw=1, color=BASELINE_COLOR,
                      label=f"atsitiktinis ({pos.mean():.2f})")
        ax_roc.set(title=f"ROC: {cls} prieš likusias", xlabel='FPR (1 − specifiškumas)',
                   ylabel='TPR (jautrumas)', xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
        ax_pr.set(title=f"PR: {cls} prieš likusias", xlabel='Jautrumas (recall)',
                  ylabel='Preciziškumas (precision)', xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
        _style_axes(ax_roc)
        _style_axes(ax_pr)
        ax_roc.legend(loc='lower right', fontsize=8, frameon=False)
        ax_pr.legend(loc='lower left', fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm, classes, title, out_path):
    """Sumaišymo matrica: eilutės – tikroji klasė, stulpeliai – prognozuota, langeliuose – objektų skaičius."""
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    vmax = cm.sum(axis=1).max()
    ax.imshow(cm, cmap=CM_CMAP, vmin=0, vmax=vmax)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, int(v), ha='center', va='center', fontsize=11,
                color='white' if v > 0.5 * vmax else '#1f1f1f')
    ax.set(title=title, xticks=range(len(classes)), yticks=range(len(classes)),
           xticklabels=classes, yticklabels=classes,
           xlabel='Prognozuota klasė', ylabel='Tikroji klasė')
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_final_model(model, name, X_test, y_test, out_dir):
    """
    Galutinis modelis ir jo įvertinimas testavimo imtyje.
    model – visa grandinė su parinktais hiperparametrais, išmokyta visoje mokymo imtyje
    (3 skyriuje – search.best_estimator_ po GridSearchCV refit, 4 skyriuje – grandinė su
    bendru k): medianos ir IQR nustatyti iš visos mokymo aibės. Testavimo imtis (neapdoroti
    duomenys su NaN) naudojama vieną kartą.
    Išsaugo:
      - testo_metrikos.csv: kiekvienos klasės preciziškumas, jautrumas, F1, ROC-AUC, PR-AUC ir
        objektų skaičius; eilutėje „Bendras“ – jų macro vidurkis,
      - tikslumas.csv: tikslumas ir balansuotas tikslumas,
      - sumaisymo_matrica.csv ir .png,
      - roc_pr_kreives.png: ROC ir PR kreivės „viena prieš likusias“.
    Grąžina {'y_pred', 'proba', 'classes'} 4 skyriaus (visi vs. atrinkti požymiai) ir
    5 skyriaus (klasifikatorių palyginimas) lentelėms.
    """
    os.makedirs(out_dir, exist_ok=True)
    classes = list(model.classes_)
    y_pred = model.predict(X_test)
    proba = model.predict_proba(X_test)

    metrics, overall = test_metrics(y_test, y_pred, proba, classes)
    metrics.to_csv(f"{out_dir}/testo_metrikos.csv", index=False)
    overall.to_csv(f"{out_dir}/tikslumas.csv", index=False)

    cm = confusion_matrix(y_test, y_pred, labels=classes)
    pd.DataFrame(cm, index=pd.Index(classes, name='tikroji / prognozuota'),
                 columns=classes).to_csv(f"{out_dir}/sumaisymo_matrica.csv")
    plot_confusion_matrix(cm, classes, f"{CLF_NAMES[name]}: testavimo imtis",
                          f"{out_dir}/sumaisymo_matrica.png")
    plot_roc_pr(y_test, {name: proba}, classes, f"{out_dir}/roc_pr_kreives.png")

    steps = ' → '.join(type(step).__name__ for step in model.named_steps.values())
    k_info = f", k = {model.named_steps['select'].k}" if 'select' in model.named_steps else ''
    print(f"Galutinis {CLF_NAMES[name]} modelis ({steps}{k_info}), "
          f"testavimo imtis: {len(y_test)} objektų")
    print(metrics.to_string(index=False))
    print(overall.to_string(index=False))
    print(pd.DataFrame(cm, index=classes, columns=classes).to_string())
    return {'y_pred': y_pred, 'proba': proba, 'classes': classes}


def knn_misclassified(search, X_train, y_train, X_test, y_test, test_res,
                      out_dir='exports/individualus_tyrimas/knn'):
    """
    kNN klaidų analizė: kiekvienam klaidingai klasifikuotam testavimo objektui –
    prognozuotos klasės tikimybė, artimiausių kaimynų klasės (pagal galutinio modelio metriką
    ir k) ir požymis, kuriuo objektas labiausiai nutolęs nuo savo tikrosios klasės mokymo
    medianos. Nuotolis |reikšmė − mediana| / IQR matuojamas normuotoje erdvėje (RobustScaler,
    tas pats mastelis, kuriuo kNN skaičiuoja atstumus); medianos – tik iš X_train.
    Išsaugo klaidingi_objektai.csv.
    """
    os.makedirs(out_dir, exist_ok=True)
    model = search.best_estimator_
    prep, knn = model[:-1], model[-1]
    classes = test_res['classes']
    y_true, y_pred = np.asarray(y_test), test_res['y_pred']
    y_tr = np.asarray(y_train)

    Z_train = pd.DataFrame(prep.transform(X_train), columns=X_train.columns)
    Z_test = prep.transform(X_test)
    scaled_med = Z_train.groupby(y_tr).median()

    rows = []
    for i in np.flatnonzero(y_true != y_pred):
        true_cls, pred_cls = y_true[i], y_pred[i]
        _, nb = knn.kneighbors(Z_test[i:i + 1])
        votes = pd.Series(y_tr[nb[0]]).value_counts()
        dev = (pd.Series(Z_test[i], index=X_train.columns) - scaled_med.loc[true_cls]).abs()
        feat = dev.idxmax()
        rows.append({'ID': X_test.index[i],
                     'tikroji klasė': true_cls,
                     'prognozuota klasė': pred_cls,
                     'prognozuotos klasės tikimybė': round(
                         test_res['proba'][i, classes.index(pred_cls)], 3),
                     'kaimynų klasės (iš k)': ' / '.join(f"{n} {c}" for c, n in votes.items()),
                     'labiausiai nutolęs požymis (IQR nuo klasės medianos)':
                         f"{feat} ({dev[feat]:.1f})"})
    out = pd.DataFrame(rows)
    out.to_csv(f"{out_dir}/klaidingi_objektai.csv", index=False)
    print(f"kNN klaidingai klasifikuoti testavimo objektai: {len(out)}")
    print(out.to_string(index=False))
    return out


# ==============================================================================
# 4. POŽYMIŲ ATRANKA
# ==============================================================================
# Filtro metodas mRMR (minimalus pertekliškumas – maksimalus reikšmingumas): požymiai renkami
# godžiai pagal reikšmingumo (abipusė informacija su klase) ir pertekliškumo (|Spearmano ρ| su
# jau atrinktais požymiais) skirtumą. Mokymo imtyje yra beveik identiškų požymių grupių, todėl
# vienmatis filtras mažą k užpildytų tos pačios informacijos kopijomis. Metodas nepriklauso nuo
# klasifikatoriaus, todėl tas pats atrankos žingsnis tinka visiems modeliams.
K_GRID = [2, 3, 5, 10, 15, 20, 25, 30, 40, 48]


def mrmr_ranking(X, y):
    """
    mRMR godusis požymių rikiavimas:
      - reikšmingumas: abipusė informacija su klase, normuota klasės entropija H(Y) (0–1),
      - pertekliškumas: vidutinė |Spearmano ρ| su jau atrinktais požymiais (0–1),
      - kiekviename žingsnyje atrenkamas požymis su didžiausiu reikšmingumo ir
        pertekliškumo skirtumu; pirmasis – didžiausio reikšmingumo požymis.
    X – užpildyta skaitinė matrica (be NaN).
    Grąžina (požymių indeksai atrankos tvarka, reikšmingumas pagal pradinį indeksą,
    pertekliškumas ir mRMR įvertis atrankos žingsnyje).
    """
    X = np.asarray(X, dtype=float)
    _, counts = np.unique(y, return_counts=True)
    p = counts / counts.sum()
    relevance = mutual_info_classif(X, y, random_state=RANDOM_STATE) / -(p * np.log(p)).sum()
    corr = np.nan_to_num(np.abs(pd.DataFrame(X).corr(method='spearman').to_numpy()))

    remaining = list(range(X.shape[1]))
    red_sum = np.zeros(X.shape[1])
    order, redundancy, scores = [], [], []
    while remaining:
        red = red_sum[remaining] / len(order) if order else np.zeros(len(remaining))
        score = relevance[remaining] - red
        i = int(np.argmax(score))
        j = remaining.pop(i)
        order.append(j)
        redundancy.append(red[i])
        scores.append(score[i])
        red_sum += corr[j]
    return np.array(order), relevance, np.array(redundancy), np.array(scores)


class MRMRSelector(SelectorMixin, BaseEstimator):
    """
    mRMR atrankos žingsnis grandinei (žingsnis 'select', parametras select__k).
    fit apskaičiuoja visą mRMR atrankos tvarką tik pateiktais (mokymo) duomenimis,
    transform palieka k pirmųjų pagal šią tvarką požymių.
    Atributai po fit:
      - order_: požymių indeksai atrankos tvarka,
      - relevance_: kiekvieno požymio reikšmingumas (pagal pradinį indeksą),
      - redundancy_, scores_: pertekliškumas ir mRMR įvertis atrankos žingsnyje (order_ tvarka).
    """

    def __init__(self, k=10):
        self.k = k

    def fit(self, X, y):
        X, y = validate_data(self, X, y)
        if not 1 <= self.k <= X.shape[1]:
            raise ValueError(f"k = {self.k} turi būti nuo 1 iki {X.shape[1]}")
        self.order_, self.relevance_, self.redundancy_, self.scores_ = mrmr_ranking(X, y)
        return self

    def _get_support_mask(self):
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[self.order_[:self.k]] = True
        return mask


def rank_features(X_train, y_train, out_dir='exports/pozymiu_atranka'):
    """
    mRMR požymių rikiavimas ataskaitai tik visoje mokymo imtyje (po užpildymo mediana ir
    RobustScaler normavimo), naudojant tą patį MRMRSelector kaip grandinėje.
    Išsaugo:
      - pozymiu_svarba.csv: visi 48 požymiai mRMR atrankos tvarka su mRMR įverčiu,
        reikšmingumu ir pertekliškumu,
      - pozymiu_svarba.png: horizontali stulpelinė diagrama (mRMR įvertis ir reikšmingumas).
    """
    os.makedirs(out_dir, exist_ok=True)
    prep = Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', RobustScaler())])
    sel = MRMRSelector(k=X_train.shape[1]).fit(prep.fit_transform(X_train), y_train)

    tab = pd.DataFrame({'vieta': np.arange(1, len(sel.order_) + 1),
                        'požymis': X_train.columns[sel.order_],
                        'mRMR_įvertis': np.round(sel.scores_, 4),
                        'reikšmingumas': np.round(sel.relevance_[sel.order_], 4),
                        'pertekliškumas': np.round(sel.redundancy_, 4)})
    tab.to_csv(f"{out_dir}/pozymiu_svarba.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.5, 10.5))
    plot_df = tab.iloc[::-1]
    ax.barh(plot_df['požymis'], plot_df['mRMR_įvertis'], color='#257de0', alpha=0.88,
            label='mRMR įvertis (reikšmingumas − pertekliškumas)')
    ax.scatter(plot_df['reikšmingumas'], plot_df['požymis'], color=BASELINE_COLOR, s=22,
               zorder=3, label='reikšmingumas')
    ax.axvline(0, color='#1f1f1f', lw=0.8)
    ax.set(
        xlabel='Įvertis',
        ylabel='Požymis (mRMR atrankos tvarka)',
        title=f'Požymių svarba pagal mRMR (mokymo imtis, n = {len(X_train)})',
    )
    _style_axes(ax)
    ax.legend(loc='lower right', fontsize=8.5, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/pozymiu_svarba.png", dpi=150)
    plt.close(fig)

    print("\nTop 15 požymių pagal mRMR (mokymo imtis):")
    print(tab.head(15).to_string(index=False))
    return tab


def build_selection_pipeline(best_estimator):
    """
    Sukuria naują neišmokytą grandinę iš 3 skyriaus geriausio modelio, įterpiant
    MRMRSelector žingsnį 'select' tiesiai prieš 'clf'.
    Klasifikatoriaus hiperparametrai lieka fiksuoti ties 3 skyriuje parinktomis reikšmėmis.
    """
    steps = [(name, clone(step)) for name, step in best_estimator.steps[:-1]]
    steps.append(('select', MRMRSelector()))
    clf_name, clf_step = best_estimator.steps[-1]
    steps.append((clf_name, clone(clf_step)))
    return Pipeline(steps)


def tune_feature_selection(best_estimator, name, X_train, y_train, cv, k_grid=None, out_dir=None):
    """
    Požymių skaičiaus k (select__k) CV tyrimas vienam klasifikatoriui per tą patį 5 dalių CV,
    klasifikatoriaus hiperparametrai fiksuoti ties 3 skyriuje parinktomis reikšmėmis.
    Išsaugo cv_deriniai.csv ir geriausias_derinys.csv (paties klasifikatoriaus geriausias k)
    out_dir (pagal nutylėjimą exports/pozymiu_atranka/<name>/). Testavimo imtis nenaudojama:
    galutinis modelis su bendru k – fit_selected_model.
    Grąžina išmokytą GridSearchCV objektą.
    """
    if k_grid is None:
        k_grid = K_GRID
    if out_dir is None:
        out_dir = f"exports/pozymiu_atranka/{name}"
    sel_pipe = build_selection_pipeline(best_estimator)
    return tune_classifier(sel_pipe, {'select__k': list(k_grid)}, X_train, y_train, cv,
                           out_dir=out_dir)


def fit_selected_model(sel_search, name, k, X_train, y_train, X_test, y_test, out_dir=None):
    """
    Pakartotinis klasifikavimas su atrinktais požymiais: 4 skyriaus grandinė
    (3 skyriaus hiperparametrai + MRMRSelector) su bendru k (export_common_k) iš naujo
    išmokoma visoje mokymo imtyje (užpildymas, normavimas ir mRMR – tik iš X_train) ir
    vieną kartą įvertinama testavimo imtyje.
    Išsaugo out_dir (pagal nutylėjimą
    exports/pozymiu_atranka/pakartotinis_klasifikavimas/<name>/):
      - atrinkti_pozymiai.csv: galutinio modelio paliktų požymių sąrašas mRMR atrankos tvarka,
      - evaluate_final_model testavimo rezultatus.
    Grąžina (išmokytas modelis, testo rezultatai, atrinktų požymių sąrašas).
    """
    if out_dir is None:
        out_dir = f"exports/pozymiu_atranka/pakartotinis_klasifikavimas/{name}"
    os.makedirs(out_dir, exist_ok=True)

    model = clone(sel_search.estimator).set_params(select__k=k).fit(X_train, y_train)

    selector = model.named_steps['select']
    idx = selector.order_[:selector.k]
    sel_df = pd.DataFrame({'vieta': np.arange(1, len(idx) + 1),
                           'požymis': X_train.columns[idx],
                           'mRMR_įvertis': np.round(selector.scores_[:selector.k], 4)})
    sel_df.to_csv(f"{out_dir}/atrinkti_pozymiai.csv", index=False)
    print(f"\n{CLF_NAMES[name]} atrinkti požymiai (k = {len(idx)}): "
          f"{', '.join(sel_df['požymis'])}")

    test_res = evaluate_final_model(model, name, X_test, y_test, out_dir=out_dir)
    return model, test_res, list(sel_df['požymis'])


def export_feature_selection_summary(base_searches, base_tests, sel_searches, sel_tests,
                                     k_common, y_test, out_dir='exports/pozymiu_atranka'):
    """
    Išsaugo 4 skyriaus bendrąsias lenteles ir grafiką:
      - k_cv.csv ir k_cv.png: CV macro-F1 (vid. ± SD) priklausomybė nuo k; legendoje –
        kiekvieno klasifikatoriaus geriausias k, vertikali linija – bendras k,
      - visi_vs_atrinkti.csv: 48 požymių (3 skyrius) ir bendro k atrinktų požymių
        (4 skyrius, fit_selected_model) CV bei testavimo rodiklių palyginimas.
    """
    os.makedirs(out_dir, exist_ok=True)
    k_rows = []
    comp_rows = []

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for name, sel_search in sel_searches.items():
        res = sel_search.cv_results_
        ks = [int(p['select__k']) for p in res['params']]
        means = np.asarray(res['mean_test_score'], dtype=float)
        stds = np.asarray(res['std_test_score'], dtype=float)
        order = np.argsort(ks)
        ks = np.asarray(ks)[order]
        means = means[order]
        stds = stds[order]

        for k_val, m_val, s_val in zip(ks, means, stds):
            k_rows.append({
                'klasifikatorius': CLF_NAMES[name],
                'k': int(k_val),
                'CV macro-F1 vid.': round(m_val, 4),
                'CV macro-F1 SD': round(s_val, 4),
                'CV macro-F1 vid. ± SD': f"{m_val:.4f} ± {s_val:.4f}",
            })

        color = CLF_COLORS[name]
        best_k = int(sel_search.best_params_['select__k'])
        best_sel_m = float(res['mean_test_score'][sel_search.best_index_])
        best_sel_s = float(res['std_test_score'][sel_search.best_index_])
        ax.plot(ks, means, 'o-', color=color, lw=2,
                label=f"{CLF_NAMES[name]} (geriausias k={best_k}: "
                      f"{best_sel_m:.4f} ± {best_sel_s:.4f})")
        ax.fill_between(ks, means - stds, means + stds, color=color, alpha=0.16)

        # Palyginimo eilutės: visi 48 vs bendras k
        base_s = base_searches[name]
        base_m = float(base_s.cv_results_['mean_test_score'][base_s.best_index_])
        base_sd = float(base_s.cv_results_['std_test_score'][base_s.best_index_])
        common_i = int(np.flatnonzero(ks == k_common)[0])
        common_m, common_s = float(means[common_i]), float(stds[common_i])
        base_pred = base_tests[name]['y_pred']
        sel_pred = sel_tests[name]['y_pred']

        for variant, k_used, cv_m, cv_sd, pred in [
            ('Visi požymiai (3 sk.)', 48, base_m, base_sd, base_pred),
            (f'Atrinkti požymiai (k={k_common})', k_common, common_m, common_s, sel_pred),
        ]:
            comp_rows.append({
                'klasifikatorius': CLF_NAMES[name],
                'variantas': variant,
                'požymių sk. k': k_used,
                'CV macro-F1 vid. ± SD': f"{cv_m:.4f} ± {cv_sd:.4f}",
                'testo tikslumas': round(accuracy_score(y_test, pred), 4),
                'testo macro-F1': round(f1_score(y_test, pred, average='macro'), 4),
                'testo balansuotas tikslumas': round(balanced_accuracy_score(y_test, pred), 4),
            })

    ax.axvline(k_common, ls='--', lw=1, color=BASELINE_COLOR, label=f'bendras k = {k_common}')
    ax.set(
        xlabel='Atrinktų požymių skaičius k',
        ylabel='CV Macro-F1 vidurkis (± SD)',
        title='Požymių atranka (mRMR): CV kokybės priklausomybė nuo k',
    )
    _style_axes(ax)
    ax.legend(loc='lower right', fontsize=8.5, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/k_cv.png", dpi=150)
    plt.close(fig)

    k_df = pd.DataFrame(k_rows)
    comp_df = pd.DataFrame(comp_rows)
    k_df.to_csv(f"{out_dir}/k_cv.csv", index=False)
    comp_df.to_csv(f"{out_dir}/visi_vs_atrinkti.csv", index=False)
    print(f"\nVisi požymiai (48) vs. atrinkti požymiai (k = {k_common}):")
    print(comp_df.to_string(index=False))
    return k_df, comp_df


def export_common_k(sel_searches, out_dir='exports/pozymiu_atranka'):
    """
    Bendro požymių skaičiaus k parinkimas visiems klasifikatoriams.
    Kiekvienam k: kiekvieno klasifikatoriaus CV macro-F1 (vid. ± SD), klasifikatorių
    vidurkių vidurkis ir SD vidurkis. Bendras k renkamas ta pačia taisykle
    (select_best_index), taikant ją klasifikatorių vidurkiui ir vidutiniam SD.
    Išsaugo k_bendras.csv ir grąžina parinktą k.
    """
    os.makedirs(out_dir, exist_ok=True)
    means, stds = {}, {}
    for name, sel_search in sel_searches.items():
        res = sel_search.cv_results_
        ks = [int(p['select__k']) for p in res['params']]
        means[CLF_NAMES[name]] = pd.Series(res['mean_test_score'], index=ks, dtype=float)
        stds[CLF_NAMES[name]] = pd.Series(res['std_test_score'], index=ks, dtype=float)
    means = pd.DataFrame(means).sort_index()
    stds = pd.DataFrame(stds).sort_index()

    avg_mean = means.mean(axis=1)
    avg_std = stds.mean(axis=1)
    best_pos = select_best_index({'mean_test_score': avg_mean.values,
                                  'std_test_score': avg_std.values})
    best_k = int(means.index[best_pos])

    df = pd.DataFrame({'k': means.index})
    for clf_name in means.columns:
        df[f'{clf_name} CV macro-F1 vid. ± SD'] = [
            f"{m:.4f} ± {s:.4f}" for m, s in zip(means[clf_name], stds[clf_name])]
    df['vidurkis'] = np.round(avg_mean.values, 4)
    df['vid. SD'] = np.round(avg_std.values, 4)
    df['parinktas'] = np.where(df['k'] == best_k, 'taip', '')
    df.to_csv(f"{out_dir}/k_bendras.csv", index=False)
    print(f"\nBendras k visiems klasifikatoriams: k = {best_k}")
    print(df.to_string(index=False))
    return best_k


# ==============================================================================
# 5. KLASIFIKATORIŲ PALYGINIMAS
# ==============================================================================

def plot_confusion_matrices(cms, classes, out_path):
    """Visų klasifikatorių sumaišymo matricos viename paveiksle (po skydelį klasifikatoriui)."""
    fig, axes = plt.subplots(1, len(cms), figsize=(4.4 * len(cms), 4.2))
    vmax = max(cm.sum(axis=1).max() for cm in cms.values())
    for ax, (name, cm) in zip(np.atleast_1d(axes), cms.items()):
        ax.imshow(cm, cmap=CM_CMAP, vmin=0, vmax=vmax)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, int(v), ha='center', va='center', fontsize=11,
                    color='white' if v > 0.5 * vmax else '#1f1f1f')
        ax.set(title=CLF_NAMES[name], xticks=range(len(classes)), yticks=range(len(classes)),
               xticklabels=classes, yticklabels=classes,
               xlabel='Prognozuota klasė', ylabel='Tikroji klasė')
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def compare_classifiers(base_searches, base_tests, sel_searches, sel_tests, k_common, X_test, y_test,
                        out_dir='exports/palyginimas'):
    """
    Grupės klasifikatorių palyginimas ta pačia testavimo imtimi (3 skyriaus modeliai su visais
    48 požymiais; 4 skyriaus rezultatai su bendru k pateikiami papildomuose stulpeliuose).
    Išsaugo:
      - suvestine.csv: po eilutę klasifikatoriui – parinkti parametrai, CV macro-F1 vid. ± SD,
        testo macro-F1, balansuotas tikslumas ir tikslumas, klasifikatoriaus geriausias k (CV),
        bendras k ir rezultatai su juo,
      - klasiu_metrikos.csv: kiekvieno klasifikatoriaus kiekvienos klasės preciziškumas,
        jautrumas, F1, ROC-AUC, PR-AUC ir objektų skaičius,
      - sumaisymo_matricos.csv ir .png: visų klasifikatorių sumaišymo matricos,
      - roc_pr_palyginimas.png: visų klasifikatorių ROC ir PR kreivės „viena prieš likusias“,
      - klaidingi_objektai.csv: visi testavimo objektai, kuriuos suklydo bent vienas
        klasifikatorius – ID, tikroji klasė, kiekvieno klasifikatoriaus prognozė ir požymių
        reikšmės (neapdorotos, su NaN).
    """
    os.makedirs(out_dir, exist_ok=True)
    y_true = np.asarray(y_test)
    classes = base_tests[next(iter(base_tests))]['classes']

    summary, per_class, cm_rows, cms = [], [], [], {}
    for name, search in base_searches.items():
        res, sel = base_tests[name], sel_searches[name]
        m = search.cv_results_['mean_test_score'][search.best_index_]
        s = search.cv_results_['std_test_score'][search.best_index_]
        k_i = [int(p['select__k']) for p in sel.cv_results_['params']].index(k_common)
        sm = sel.cv_results_['mean_test_score'][k_i]
        ss = sel.cv_results_['std_test_score'][k_i]
        params = ', '.join(f"{k.removeprefix('clf__')}={v}" for k, v in search.best_params_.items())
        summary.append({
            'klasifikatorius': CLF_NAMES[name],
            'parinkti parametrai': params,
            'CV macro-F1 vid. ± SD': f"{m:.4f} ± {s:.4f}",
            'testo macro-F1': round(f1_score(y_true, res['y_pred'], average='macro'), 4),
            'testo balansuotas tikslumas': round(balanced_accuracy_score(y_true, res['y_pred']), 4),
            'testo tikslumas': round(accuracy_score(y_true, res['y_pred']), 4),
            'klaidų sk.': int((y_true != res['y_pred']).sum()),
            'geriausias k (CV)': int(sel.best_params_['select__k']),
            'bendras k': k_common,
            'CV macro-F1 su bendru k': f"{sm:.4f} ± {ss:.4f}",
            'testo macro-F1 su bendru k': round(f1_score(y_true, sel_tests[name]['y_pred'],
                                                  average='macro'), 4),
        })
        metrics, _ = test_metrics(y_true, res['y_pred'], res['proba'], classes)
        per_class.append(metrics.assign(klasifikatorius=CLF_NAMES[name]))
        cms[name] = confusion_matrix(y_true, res['y_pred'], labels=classes)
        for cls, row in zip(classes, cms[name]):
            cm_rows.append({'klasifikatorius': CLF_NAMES[name], 'tikroji / prognozuota': cls,
                            **dict(zip(classes, row))})

    summary = pd.DataFrame(summary)
    summary.to_csv(f"{out_dir}/suvestine.csv", index=False)
    per_class = pd.concat(per_class, ignore_index=True)
    per_class = per_class[['klasifikatorius'] + [c for c in per_class if c != 'klasifikatorius']]
    per_class.to_csv(f"{out_dir}/klasiu_metrikos.csv", index=False)
    pd.DataFrame(cm_rows).to_csv(f"{out_dir}/sumaisymo_matricos.csv", index=False)
    plot_confusion_matrices(cms, classes, f"{out_dir}/sumaisymo_matricos.png")
    plot_roc_pr(y_true, {n: r['proba'] for n, r in base_tests.items()}, classes,
                f"{out_dir}/roc_pr_palyginimas.png")

    # objektai, kuriuos suklydo bent vienas klasifikatorius
    wrong = np.zeros(len(y_true), dtype=bool)
    for res in base_tests.values():
        wrong |= y_true != res['y_pred']
    errors = pd.DataFrame({'ID': X_test.index[wrong], 'tikroji klasė': y_true[wrong]})
    for name, res in base_tests.items():
        errors[f"{CLF_NAMES[name]} prognozė"] = res['y_pred'][wrong]
    errors['suklydusių sk.'] = sum((errors[f"{CLF_NAMES[n]} prognozė"] != errors['tikroji klasė'])
                                   for n in base_tests).astype(int)
    errors = pd.concat([errors.reset_index(drop=True),
                        X_test.loc[wrong].reset_index(drop=True)], axis=1)
    errors = errors.sort_values(['suklydusių sk.', 'ID'], ascending=[False, True])
    errors.to_csv(f"{out_dir}/klaidingi_objektai.csv", index=False)

    print("\nKlasifikatorių palyginimas (testavimo imtis):")
    print(summary.to_string(index=False))
    print(f"Klaidingai klasifikuoti testavimo objektai (bent vieno klasifikatoriaus): {len(errors)}")
    print(errors.iloc[:, :6].to_string(index=False))
    return summary, per_class, errors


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
    knn_test = evaluate_final_model(knn_search.best_estimator_, 'knn', X_test, y_test,
                                    out_dir='exports/individualus_tyrimas/knn')
    knn_misclassified(knn_search, X_train, y_train, X_test, y_test, knn_test)

    nb_search = tune_classifier(pipelines['naive_bayes'], NB_PARAM_GRID, X_train, y_train, cv,
                                out_dir='exports/individualus_tyrimas/naive_bayes')
    nb_test = evaluate_final_model(nb_search.best_estimator_, 'naive_bayes', X_test, y_test,
                                   out_dir='exports/individualus_tyrimas/naive_bayes')

    rf_search = tune_classifier(pipelines['forest_ri'], FOREST_PARAM_GRID, X_train, y_train, cv,
                                out_dir='exports/individualus_tyrimas/forest_ri')
    rf_test = evaluate_final_model(rf_search.best_estimator_, 'forest_ri', X_test, y_test,
                                   out_dir='exports/individualus_tyrimas/forest_ri')

    # 4 skyrius
    rank_features(X_train, y_train)
    knn_sel_search = tune_feature_selection(knn_search.best_estimator_, 'knn', X_train, y_train, cv)
    nb_sel_search = tune_feature_selection(nb_search.best_estimator_, 'naive_bayes',
                                           X_train, y_train, cv)
    rf_sel_search = tune_feature_selection(rf_search.best_estimator_, 'forest_ri',
                                           X_train, y_train, cv)
    sel_searches = {'knn': knn_sel_search, 'naive_bayes': nb_sel_search,
                    'forest_ri': rf_sel_search}
    k_common = export_common_k(sel_searches)

    knn_sel_model, knn_sel_test, knn_sel_cols = fit_selected_model(
        knn_sel_search, 'knn', k_common, X_train, y_train, X_test, y_test)
    nb_sel_model, nb_sel_test, nb_sel_cols = fit_selected_model(
        nb_sel_search, 'naive_bayes', k_common, X_train, y_train, X_test, y_test)
    rf_sel_model, rf_sel_test, rf_sel_cols = fit_selected_model(
        rf_sel_search, 'forest_ri', k_common, X_train, y_train, X_test, y_test)
    base_searches = {'knn': knn_search, 'naive_bayes': nb_search, 'forest_ri': rf_search}
    base_tests = {'knn': knn_test, 'naive_bayes': nb_test, 'forest_ri': rf_test}
    sel_tests = {'knn': knn_sel_test, 'naive_bayes': nb_sel_test, 'forest_ri': rf_sel_test}
    export_feature_selection_summary(base_searches, base_tests, sel_searches, sel_tests,
                                     k_common, y_test)

    # 5 skyrius
    compare_classifiers(base_searches, base_tests, sel_searches, sel_tests, k_common,
                        X_test, y_test)
