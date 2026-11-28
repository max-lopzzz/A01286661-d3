"""
Primera parte del experimento: Q-Learning vs A* en los laberintos asignados.

  1. Repeticiones: la configuración elegida con N semillas por laberinto.
  2. Recompensas: las mías (-1 / -10 / +10) vs las del Q-Learning de referencia
     del TestBed (-1 por paso, +100 en la meta, sin castigo por chocar).
  3. Barrido de α (tasa de aprendizaje).

Escribe experimentos/repeticiones.csv (una fila por corrida) y
experimentos/resumen.md (tablas de promedio ± desviación).

Uso:
  python experimentos.py                  # 10 semillas
  python experimentos.py --semillas 5
"""

import argparse
import csv
import math
import statistics as st
import time
from pathlib import Path

from astar import Laberinto, a_estrella
from qlearning import Ambiente, config_por_defecto, entrenar, episodio_convergencia, ruta_greedy

LABERINTOS = ["laberinto_Facil", "laberinto_Medio", "laberinto_Dificil"]

RECOMPENSAS = {
    "propias (-1/-10/+10)": dict(r_paso=-1.0, r_choque=-10.0, r_meta=10.0),
    "referencia (-1/-1/+100)": dict(r_paso=-1.0, r_choque=-1.0, r_meta=100.0),
}


def correr(ruta_lab: Path, semilla: int, recompensas: dict, **cambios) -> dict:
    amb = Ambiente.desde_json(ruta_lab, **recompensas)
    cfg = config_por_defecto(amb)
    cfg.update(cambios)
    cfg["semilla"] = semilla
    cfg["eps_decaimiento"] = math.exp(math.log(cfg["eps_min"] / cfg["eps_inicial"]) / (0.6 * cfg["episodios"]))
    t0 = time.perf_counter()
    agente, filas, nodos = entrenar(amb, cfg, verbose=False)
    ruta, ok = ruta_greedy(agente, amb, amb.ancho * amb.alto)
    t = time.perf_counter() - t0
    return {
        "llega": int(ok),
        "pasos_final": len(ruta) - 1 if ok else "",
        "ep_convergencia": episodio_convergencia(filas) or "",
        "pct_episodios_meta": round(100 * sum(f["llego_meta"] for f in filas) / len(filas), 2),
        "choques_totales": sum(f["choques"] for f in filas),
        "pasos_totales": sum(f["pasos"] for f in filas),
        "nodos": len(nodos),
        "tiempo_s": round(t, 4),
        "episodios": cfg["episodios"],
        "alpha": cfg["alpha"],
    }


def media_desv(xs):
    xs = [x for x in xs if x != ""]
    if not xs:
        return "—"
    if len(xs) == 1:
        return f"{xs[0]:.1f}"
    return f"{st.mean(xs):.1f} ± {st.stdev(xs):.1f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--semillas", type=int, default=10)
    args = p.parse_args()
    semillas = list(range(1, args.semillas + 1))
    out = Path("experimentos")
    out.mkdir(exist_ok=True)

    filas = []
    experimentos = []
    for nombre_r, rec in RECOMPENSAS.items():
        experimentos.append(("recompensas", nombre_r, rec, {}))
    for a in (0.1, 0.5, 0.9):  # 0.9 = configuración por defecto
        experimentos.append(("alpha", f"α={a}", RECOMPENSAS["propias (-1/-10/+10)"], {"alpha": a}))

    for lab in LABERINTOS:
        ruta_lab = Path("laberintos") / f"{lab}.json"
        L = Laberinto.desde_json(ruta_lab)
        t0 = time.perf_counter()
        r_astar, exp_astar = a_estrella(L)
        filas.append({"laberinto": lab, "experimento": "A*", "variante": "A*", "semilla": "",
                      "llega": 1, "pasos_final": len(r_astar) - 1, "ep_convergencia": "",
                      "pct_episodios_meta": "", "choques_totales": 0, "pasos_totales": "",
                      "nodos": len(exp_astar), "tiempo_s": round(time.perf_counter() - t0, 6),
                      "episodios": "", "alpha": ""})
        for exp, variante, rec, cambios in experimentos:
            if exp == "alpha" and variante == "α=0.9":
                continue                                # igual a "propias": no se repite
            for s in semillas:
                r = correr(ruta_lab, s, rec, **cambios)
                filas.append({"laberinto": lab, "experimento": exp, "variante": variante, "semilla": s, **r})
                print(f"{lab:18} {variante:24} semilla={s:>2}  pasos={r['pasos_final']!s:>3}  "
                      f"conv={r['ep_convergencia']!s:>5}  choques={r['choques_totales']:>7}  t={r['tiempo_s']:.2f}s")

    with open(out / "repeticiones.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)

    # ---------- resumen
    lineas = [f"# Resumen de experimentos ({len(semillas)} semillas: {semillas[0]}–{semillas[-1]})", ""]
    variantes = [("A*", "A*")] + [(e, v) for e, v, _, _ in experimentos]
    variantes = [(e, v) for e, v in variantes]
    lineas += ["| Laberinto | Agente / variante | % rutas que llegan | Pasos ruta final | Episodios para converger "
               "| % episodios que llegan | Choques en entrenamiento | Nodos | Tiempo (s) |",
               "|---|---|---|---|---|---|---|---|---|"]
    for lab in LABERINTOS:
        for exp, var in variantes:
            if exp == "alpha" and var == "α=0.9":
                sel = [f for f in filas if f["laberinto"] == lab and f["variante"] == "propias (-1/-10/+10)"]
            else:
                sel = [f for f in filas if f["laberinto"] == lab and f["variante"] == var]
            if not sel:
                continue
            etiqueta = "A*" if exp == "A*" else f"Q-Learning, {var}"
            lineas.append(
                f"| {lab.replace('laberinto_', '')} | {etiqueta} | {100 * sum(f['llega'] for f in sel) / len(sel):.0f} % "
                f"| {media_desv([f['pasos_final'] for f in sel])} | {media_desv([f['ep_convergencia'] for f in sel])} "
                f"| {media_desv([f['pct_episodios_meta'] for f in sel])} | {media_desv([f['choques_totales'] for f in sel])} "
                f"| {media_desv([f['nodos'] for f in sel])} | {st.mean(f['tiempo_s'] for f in sel):.4f} |")
    (out / "resumen.md").write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print("\n".join(lineas))


if __name__ == "__main__":
    main()
