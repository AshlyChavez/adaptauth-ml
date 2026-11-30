"""
AdaptAuth-ML · Prueba temporal en julio y agosto de SuspiciousLogin (meses no usados durante el desarrollo).

El modelo se entrena con diciembre a marzo y se calibra con abril, igual que en la validación principal, y se
evalúa una sola vez en julio y agosto. Se comparan la v11 (variables de contexto) y la v12 (más las variables
por usuario), con la decisión escalonada. Se describe además la composición de los sospechosos por país.
Uso:
    python run_prueba_temporal.py --data ruta/suspicious_logins_public_v1.csv
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).parent / "src"))
import adaptauth as aa  # noqa: E402
from modelo_adaptauth import ModeloAdaptAuth  # noqa: E402
from run_suspiciouslogin import preparar  # noqa: E402

OUT = Path(__file__).parent / "results_prueba_temporal"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    raw = pd.read_csv(args.data)
    d, X12, _ = preparar(raw); _, X11, _ = preparar(raw, usuario=False)
    mes = d["month"].replace({12: 0}).to_numpy()
    tr, va, jul_ago, may_jun = mes <= 3, mes == 4, np.isin(mes, [7, 8]), np.isin(mes, [5, 6])
    y = d["anomalo"].to_numpy(); cfg = aa.Config(cold_start_otp=False, label="anomalo")
    dv = d[va].reset_index(drop=True); res = {}
    for nombre, X in (("v11", X11), ("v12", X12)):
        m = ModeloAdaptAuth(seed=42).fit(X[tr].to_numpy(), y[tr])
        cal = aa.calibrate(dv.assign(c_i=0.0), m.predict_proba(X[va].to_numpy())[:, 1], cfg, (1.0,))
        R = m.predict_proba(X[jul_ago].to_numpy())[:, 1]
        dec = aa.decide_escalonado(R, cal["theta1"], cal["theta2"], d.loc[jul_ago, "impossible_travel"].to_numpy())
        met = aa.binary_metrics(y[jul_ago], (dec >= 1).astype(int))
        res[nombre] = dict(**{k: met[k] for k in ("f1", "precision", "recall", "fpr", "tp", "fp")},
                           auc_pr=float(average_precision_score(y[jul_ago], R)), theta1=cal["theta1"])
    def pais(mask):
        s = d.loc[mask & (y == 1), "ip_country"].value_counts()
        return dict(sospechosos=int(s.sum()), principal=s.index[0], principal_n=int(s.iloc[0]),
                    proporcion_principal=float(s.iloc[0] / s.sum()))
    res["eventos_julio_agosto"] = int(jul_ago.sum())
    res["composicion"] = dict(julio_agosto=pais(jul_ago), mayo_junio=pais(may_jun))
    (OUT / "prueba_temporal.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
