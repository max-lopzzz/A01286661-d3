"""
Curvas de aprendizaje a partir de resultados/<laberinto>/entrenamiento.csv
y gráfica de los experimentos (experimentos/repeticiones.csv).

Uso:
  python graficar.py          # escribe graficas/*.png
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from qlearning import episodio_convergencia  # noqa: E402

LABERINTOS = [("laberinto_Facil", "Fácil 8×8", 14), ("laberinto_Medio", "Medio 15×15", 28),
              ("laberinto_Dificil", "Difícil 25×25", 48)]
AZUL, NARANJA, GRIS, VERDE = "#2f6fd6", "#e0802f", "#9aa3b2", "#2e9e5b"


def leer(ruta: Path):
    with open(ruta, encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    for r in filas:
        for k in ("episodio", "pasos", "llego_meta", "greedy_llega", "choques"):
            r[k] = int(r[k])
        r["recompensa_total"] = float(r["recompensa_total"])
        r["pasos_greedy"] = int(r["pasos_greedy"]) if r["pasos_greedy"] else ""
    return filas


def media_movil(xs, n=20):
    out, acc = [], 0.0
    for i, x in enumerate(xs):
        acc += x
        if i >= n:
            acc -= xs[i - n]
        out.append(acc / min(i + 1, n))
    return out


def curvas():
    fig, ejes = plt.subplots(2, 3, figsize=(15, 8))
    for col, (lab, titulo, optimo) in enumerate(LABERINTOS):
        filas = leer(Path("resultados") / lab / "entrenamiento.csv")
        ep = [f["episodio"] for f in filas]
        pasos = [f["pasos"] for f in filas]
        rec = [f["recompensa_total"] for f in filas]
        conv = episodio_convergencia(filas)

        ax = ejes[0][col]
        ax.plot(ep, pasos, color=GRIS, lw=0.6, alpha=0.6, label="pasos por episodio")
        ax.plot(ep, media_movil(pasos), color=AZUL, lw=1.8, label="media móvil (20 ep.)")
        ax.axhline(optimo, color=VERDE, ls="--", lw=1.2, label=f"óptimo A* = {optimo}")
        ax.set_yscale("log")
        ax.set_title(f"{titulo} — pasos por episodio")
        ax.set_xlabel("episodio"); ax.set_ylabel("pasos (escala log)")

        ax2 = ejes[1][col]
        ax2.plot(ep, rec, color=GRIS, lw=0.6, alpha=0.6, label="recompensa total")
        ax2.plot(ep, media_movil(rec), color=NARANJA, lw=1.8, label="media móvil (20 ep.)")
        ax2.set_yscale("symlog", linthresh=50)
        ax2.set_title(f"{titulo} — recompensa total por episodio")
        ax2.set_xlabel("episodio"); ax2.set_ylabel("recompensa (escala symlog)")

        for a in (ax, ax2):
            if conv:
                a.axvline(conv, color="#c0392b", ls=":", lw=1.5, label=f"converge: episodio {conv}")
            a.grid(alpha=0.25)
            a.legend(fontsize=8, loc="upper right" if a is ax else "lower right")
    fig.suptitle("Curvas de aprendizaje de Q-Learning (semilla 42, α=0.9, γ=0.95, ε 1.0→0.05)", fontsize=13)
    fig.tight_layout()
    fig.savefig("graficas/curvas_aprendizaje.png", dpi=130)
    plt.close(fig)


def zoom_inicio():
    """Primeros 200 episodios: aquí es donde se ve el aprendizaje."""
    fig, ejes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (lab, titulo, optimo) in zip(ejes, LABERINTOS):
        filas = leer(Path("resultados") / lab / "entrenamiento.csv")[:200]
        ep = [f["episodio"] for f in filas]
        ax.plot(ep, [f["pasos"] for f in filas], color=AZUL, lw=1, label="pasos del episodio (con ε)")
        ax.plot(ep, [f["pasos_greedy"] if f["pasos_greedy"] != "" else None for f in filas],
                color=VERDE, lw=2, label="pasos de la ruta greedy (sin ε)")
        ax.axhline(optimo, color=VERDE, ls="--", lw=1)
        conv = episodio_convergencia(leer(Path("resultados") / lab / "entrenamiento.csv"))
        if conv and conv <= 200:
            ax.axvline(conv, color="#c0392b", ls=":", lw=1.5, label=f"converge: ep. {conv}")
        ax.set_yscale("log"); ax.set_title(f"{titulo} — primeros 200 episodios")
        ax.set_xlabel("episodio"); ax.set_ylabel("pasos (log)"); ax.grid(alpha=0.25); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("graficas/curvas_inicio.png", dpi=130)
    plt.close(fig)


def experimentos():
    ruta = Path("experimentos/repeticiones.csv")
    if not ruta.exists():
        return
    with open(ruta, encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    variantes = ["α=0.1", "α=0.5", "propias (-1/-10/+10)", "referencia (-1/-1/+100)"]
    etiquetas = ["α=0.1", "α=0.5", "α=0.9\n(propias)", "α=0.9\nrecomp. TestBed"]
    colores = ["#b8c4d9", "#7f97c4", AZUL, NARANJA]
    fig, ejes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (lab, titulo, _) in zip(ejes, LABERINTOS):
        datos = []
        for v in variantes:
            datos.append([int(r["ep_convergencia"]) for r in filas
                          if r["laberinto"] == lab and r["variante"] == v and r["ep_convergencia"]])
        bp = ax.boxplot(datos, labels=etiquetas, patch_artist=True, widths=0.55)
        for caja, c in zip(bp["boxes"], colores):
            caja.set_facecolor(c)
        ax.set_yscale("log"); ax.set_title(f"{titulo}: episodios para converger (10 semillas)")
        ax.set_ylabel("episodios (log)"); ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig("graficas/convergencia_variantes.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    Path("graficas").mkdir(exist_ok=True)
    curvas()
    zoom_inicio()
    experimentos()
    print("Gráficas en graficas/")
