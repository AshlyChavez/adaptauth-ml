"""
AdaptAuth-ML v12 · Validación externa en un conjunto independiente de inicios de sesión.

Conjunto: login_events.csv.gz del repositorio Addin2nd/ato-risk-scoring (licencia MIT): 332 869 intentos de
inicio de sesión sintéticos de 2 500 usuarios en cuatro meses (mayo a agosto), con el esquema del conjunto
RBA de Wiefling et al. (2022) y campañas de toma de cuenta inyectadas. Etiqueta: is_account_takeover.
El conjunto no se usó en ninguna versión anterior del modelo.

Protocolo (fijado antes de ejecutar, sin ajustes posteriores):
  - Solo inicios exitosos, como en SuspiciousLogin.
  - C1 reconstruye, a partir de los eventos crudos y solo con eventos anteriores, las mismas variables
    de SuspiciousLogin (temporales, red y ubicación, historial) y las 8 variables por usuario de la v12.
    El tipo de dispositivo cumple el papel de login_type. Se excluyen is_attack_ip, asn_type y scenario.
  - Partición temporal: entrenamiento mayo-junio, validación julio, prueba agosto.
  - Misma configuración del clasificador (HistGradientBoosting, semilla 42), misma calibración de θ1 y θ2
    y misma decisión escalonada. Línea base: las mismas reglas ponderadas, calibradas al mismo FPR de validación.
  - Inferencia: bootstrap por usuario (2 000 réplicas) y McNemar exacto. Una sola evaluación en la prueba.
Uso:
    python run_validacion_externa.py --data ruta/login_events.csv.gz
"""
import argparse
import json
import sys
from collections import Counter, deque
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).parent / "src"))
import adaptauth as aa  # noqa: E402
from modelo_adaptauth import ModeloAdaptAuth  # noqa: E402
from run_suspiciouslogin import GRUPOS, REGLAS, VARIABLES_USUARIO, variables_usuario  # noqa: E402
from run_validacion_pi13 import SEMILLAS, bootstrap_usuario, mcnemar, umbral_para_fpr  # noqa: E402

OUT = Path(__file__).parent / "results_validacion_externa"
CONTINENTE = {"AU": "OC", "BR": "SA", "DE": "EU", "GB": "EU", "HK": "AS", "ID": "AS", "IN": "AS", "JP": "AS",
              "KR": "AS", "MY": "AS", "NG": "AF", "NL": "EU", "PH": "AS", "RU": "EU", "SA": "AS", "SG": "AS",
              "TH": "AS", "US": "NA", "VN": "AS"}
CENTROIDE = {"AU": (-25.3, 133.8), "BR": (-14.2, -51.9), "DE": (51.2, 10.5), "GB": (55.4, -3.4), "HK": (22.3, 114.2),
             "ID": (-0.8, 113.9), "IN": (20.6, 79.0), "JP": (36.2, 138.3), "KR": (35.9, 127.8), "MY": (4.2, 101.9),
             "NG": (9.1, 8.7), "NL": (52.1, 5.3), "PH": (12.9, 121.8), "RU": (61.5, 105.3), "SA": (23.9, 45.1),
             "SG": (1.35, 103.8), "TH": (15.9, 100.99), "US": (37.1, -95.7), "VN": (14.1, 108.3)}


def km(a, b):
    if a is None or b is None or a == b:
        return 0.0
    (la1, lo1), (la2, lo2) = np.radians(CENTROIDE[a]), np.radians(CENTROIDE[b])
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return float(6371 * 2 * np.arcsin(np.sqrt(h)))


def construir(raw: pd.DataFrame) -> pd.DataFrame:
    """C1: variables equivalentes a las de SuspiciousLogin, calculadas solo con eventos anteriores."""
    d = raw[raw.login_successful == 1].copy()
    d["ts"] = pd.to_datetime(d.login_ts)
    d = d.sort_values(["user_id", "ts"]).reset_index(drop=True)
    d["actor_pseudo_id"] = d.user_id
    d["anomalo"] = d.is_account_takeover.astype(int)
    d["login_type"] = d.device_type.fillna("desconocido")
    d["red"] = d.ip.str.rsplit(".", n=1).str[0]
    h = d.ts.dt.hour
    d["event_hour"], d["day_of_week"] = h, d.ts.dt.dayofweek
    d["is_weekend"] = (d.day_of_week >= 5).astype(int)
    d["is_business_hours"] = ((h >= 8) & (h < 18) & (d.day_of_week < 5)).astype(int)
    d["is_night_login"] = (h < 6).astype(int)
    d["month"] = d.ts.dt.month
    d["ip_version"] = 4
    cols = {k: [] for k in ["new_ip", "is_new_country", "is_new_region", "is_new_city", "distinct_countries_cumulative",
                            "distinct_regions_cumulative", "distinct_cities_cumulative", "country_changed", "continent_changed",
                            "distinct_ips_7d", "distinct_ips_30d", "countries_seen_30d", "regions_seen_30d", "cities_seen_30d",
                            "multiple_country_logins_24h", "travel_distance_km", "travel_speed_kmh", "logins_24h", "logins_7d",
                            "logins_30d", "hours_since_last_login", "days_since_first_login", "avg_logins_per_day",
                            "abnormal_login_hour", "historial_disponible"]}
    for _, g in d.groupby("user_id", sort=False):
        vistos = {"ip": set(), "country": set(), "region": set(), "city": set()}
        ventana = deque(); horas = []; prev = None; primero = None
        for ts, ip, co, re_, ci, hr in zip(g.ts, g.ip, g.country, g.region, g.city, g.event_hour):
            while ventana and (ts - ventana[0][0]).total_seconds() > 30 * 86400:
                ventana.popleft()
            actual = dict(ip=ip, co=co, re=re_, ci=ci); pos_ = dict(ip=1, co=2, re=3, ci=4)
            def dist(campo, dias):
                return len({v[pos_[campo]] for v in ventana if (ts - v[0]).total_seconds() <= dias * 86400} | {actual[campo]})
            for k, v, campo in (("new_ip", ip, "ip"), ("is_new_country", co, "country"), ("is_new_region", re_, "region"), ("is_new_city", ci, "city")):
                cols[k].append(int(v not in vistos[campo])); vistos[campo].add(v)
            cols["distinct_countries_cumulative"].append(len(vistos["country"]))
            cols["distinct_regions_cumulative"].append(len(vistos["region"]))
            cols["distinct_cities_cumulative"].append(len(vistos["city"]))
            pco = prev[2] if prev else None
            cols["country_changed"].append(int(prev is not None and co != pco))
            cols["continent_changed"].append(int(prev is not None and CONTINENTE.get(co) != CONTINENTE.get(pco)))
            cols["distinct_ips_7d"].append(dist("ip", 7)); cols["distinct_ips_30d"].append(dist("ip", 30))
            cols["countries_seen_30d"].append(dist("co", 30)); cols["regions_seen_30d"].append(dist("re", 30))
            cols["cities_seen_30d"].append(dist("ci", 30))
            cols["multiple_country_logins_24h"].append(int(dist("co", 1) > 1))
            gap_h = (ts - prev[0]).total_seconds() / 3600 if prev else 0.0
            dkm = km(pco, co) if prev else 0.0
            cols["travel_distance_km"].append(dkm)
            cols["travel_speed_kmh"].append(dkm / max(gap_h, 1 / 60) if prev else 0.0)
            n24 = sum((ts - v[0]).total_seconds() <= 86400 for v in ventana)
            n7 = sum((ts - v[0]).total_seconds() <= 7 * 86400 for v in ventana)
            cols["logins_24h"].append(n24); cols["logins_7d"].append(n7); cols["logins_30d"].append(len(ventana))
            cols["hours_since_last_login"].append(gap_h)
            dias = (ts - primero).total_seconds() / 86400 if primero is not None else 0.0
            cols["days_since_first_login"].append(dias)
            cols["avg_logins_per_day"].append(len(horas) / max(dias, 1.0))
            if len(horas) >= 3:
                ang = np.radians(np.array(horas) * 15); media = np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) / 15 % 24
                dif = abs(hr - media); cols["abnormal_login_hour"].append(int(min(dif, 24 - dif) >= 6))
            else:
                cols["abnormal_login_hour"].append(0)
            cols["historial_disponible"].append(int(prev is not None))
            ventana.append((ts, ip, co, re_, ci)); horas.append(hr)
            if primero is None:
                primero = ts
            prev = (ts, ip, co)
    for k, v in cols.items():
        d[k] = v
    d["impossible_travel"] = (d.travel_speed_kmh > 900).astype(int)
    d["geo_jump"] = ((d.country_changed == 1) & (d.hours_since_last_login < 24)).astype(int)
    d["geo_cambio_continente"] = d.continent_changed
    # usuarios distintos en la misma red /24 en las 24 h previas (todas las cuentas, solo eventos anteriores)
    orden = d.sort_values("ts"); vent = deque(); cuenta = {}; res = {}
    for i, ts, red, u in zip(orden.index, orden.ts, orden.red, orden.user_id):
        while vent and (ts - vent[0][0]).total_seconds() > 86400:
            _, r0, u0 = vent.popleft(); cuenta[r0][u0] -= 1
            if cuenta[r0][u0] == 0:
                del cuenta[r0][u0]
        res[i] = len(cuenta.get(red, {}).keys() | {u})
        vent.append((ts, red, u)); cuenta.setdefault(red, Counter())[u] += 1
    d["distinct_users_per_network_24h"] = pd.Series(res)
    d["continent"] = d.country.map(CONTINENTE)
    return d


def preparar_externo(d: pd.DataFrame, tr: np.ndarray):
    top = d.loc[tr, "country"].value_counts().index[:15]
    d["ip_country"] = np.where(d.country.isin(top), d.country, "Otro")
    num = [c for g in GRUPOS.values() for c in g]
    X = pd.get_dummies(d[num + ["login_type", "continent", "ip_country"]], columns=["login_type", "continent", "ip_country"],
                       dummy_na=True, dtype=float)
    X = pd.concat([X, variables_usuario(d)], axis=1).fillna(0.0)
    d["c_i"] = sum(w * d[r].astype(float) for r, w in REGLAS.items())
    d["arranque_frio"] = 0
    return X


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    d = construir(pd.read_csv(args.data))
    tr, va, te = (d.month <= 6).to_numpy(), (d.month == 7).to_numpy(), (d.month == 8).to_numpy()
    X = preparar_externo(d, tr)
    y = d.anomalo.to_numpy(); dv, dt = d[va].reset_index(drop=True), d[te].reset_index(drop=True)
    cfg = aa.Config(cold_start_otp=False, label="anomalo")

    def correr(seed):
        m = ModeloAdaptAuth(seed=seed).fit(X[tr].to_numpy(), y[tr])
        pv, pt = m.predict_proba(X[va].to_numpy())[:, 1], m.predict_proba(X[te].to_numpy())[:, 1]
        cal = aa.calibrate(dv.assign(c_i=0.0), pv, cfg, (1.0,))
        dec = aa.decide_escalonado(pt, cal["theta1"], cal["theta2"], dt.impossible_travel.to_numpy())
        return m, pv, pt, cal, dec

    m, pv, pt, cal, dec = correr(42)
    yt, yv = dt.anomalo.to_numpy(), dv.anomalo.to_numpy()
    pred = (dec >= 1).astype(int); met = aa.binary_metrics(yt, pred)
    # F1 frente a la meta: bootstrap por usuario
    u, inv = np.unique(dt.user_id, return_inverse=True)
    sm = lambda v: np.bincount(inv, weights=v.astype(float), minlength=len(u))
    tp, fp, pos = sm((pred == 1) & (yt == 1)), sm((pred == 1) & (yt == 0)), sm(yt == 1)
    rng = np.random.default_rng(42); f1b = []
    for _ in range(2000):
        w = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)).astype(float)
        TP, FP, P = w @ tp, w @ fp, w @ pos
        f1b.append(2 * TP / max(2 * TP + FP + (P - TP), 1e-9))
    f1b = np.array(f1b)
    # línea base de reglas calibrada al mismo FPR de validación
    rr = np.random.default_rng(42)
    cv, ct = dv.c_i.to_numpy() + rr.uniform(0, 1e-6, len(dv)), dt.c_i.to_numpy() + rr.uniform(0, 1e-6, len(dt))
    fpr_val = aa.binary_metrics(yv, (pv > cal["theta1"]).astype(int))["fpr"]
    pred_reg = (ct > umbral_para_fpr(cv, yv, fpr_val)).astype(int); mr = aa.binary_metrics(yt, pred_reg)
    boot = bootstrap_usuario(dt.user_id.to_numpy(), yt, pred_reg, pred)
    mc = mcnemar(yt, pred_reg, pred)
    semillas = []
    for s in SEMILLAS:
        _, _, pts, _, decs = correr(s); ms = aa.binary_metrics(yt, (decs >= 1).astype(int))
        semillas.append(dict(semilla=s, f1=ms["f1"], precision=ms["precision"], recall=ms["recall"], fpr=ms["fpr"],
                             auc_pr=float(average_precision_score(yt, pts)), bloqueos_legitimos=int(((decs == 2) & (yt == 0)).sum())))
    seg = d[te].assign(dec=dec, y=yt)
    por_escenario = seg.groupby("scenario").apply(lambda g: pd.Series(dict(eventos=len(g), acceso=int((g.dec == 0).sum()),
                                                                          otp=int((g.dec == 1).sum()), bloqueo=int((g.dec == 2).sum())))).reset_index()
    res = dict(
        conjunto=dict(fuente="github.com/Addin2nd/ato-risk-scoring, data/login_events.csv.gz (MIT)", sintetico=True,
                      eventos_exitosos=int(len(d)), usuarios=int(d.user_id.nunique()),
                      particion=dict(entrenamiento=int(tr.sum()), validacion=int(va.sum()), prueba=int(te.sum()),
                                     tomas_de_cuenta_prueba=int(yt.sum()), usuarios_prueba=int(len(u)))),
        adaptauth_v12=dict(auc_roc=float(roc_auc_score(yt, pt)), auc_pr=float(average_precision_score(yt, pt)),
                           f1=met["f1"], precision=met["precision"], recall=met["recall"], fpr=met["fpr"],
                           ic95_f1=[float(np.quantile(f1b, .025)), float(np.quantile(f1b, .975))], p_f1_menor_igual_060=float((f1b <= 0.60).mean()),
                           theta1=cal["theta1"], theta2=cal["theta2"],
                           decisiones=dict(acceso_legitimos=int(((dec == 0) & (yt == 0)).sum()), acceso_ataques=int(((dec == 0) & (yt == 1)).sum()),
                                           otp_legitimos=int(((dec == 1) & (yt == 0)).sum()), otp_ataques=int(((dec == 1) & (yt == 1)).sum()),
                                           bloqueo_legitimos=int(((dec == 2) & (yt == 0)).sum()), bloqueo_ataques=int(((dec == 2) & (yt == 1)).sum())),
                           semillas=semillas),
        reglas_igual_fpr=dict(auc_roc=float(roc_auc_score(yt, dt.c_i)), auc_pr=float(average_precision_score(yt, dt.c_i)),
                              f1=mr["f1"], precision=mr["precision"], recall=mr["recall"], fpr=mr["fpr"], fpr_validacion_objetivo=fpr_val),
        bootstrap_usuario=boot, mcnemar=mc, decisiones_por_escenario=por_escenario.to_dict(orient="records"),
    )
    (OUT / "validacion_externa.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps({k: res[k] for k in ("conjunto", "reglas_igual_fpr")}, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res["adaptauth_v12"].items() if k != "semillas"}, indent=1, ensure_ascii=False))
    print(pd.DataFrame(semillas).round(4).to_string(index=False)); print(json.dumps(boot, indent=1)); print(mc)
    print(por_escenario.to_string(index=False))


if __name__ == "__main__":
    main()
