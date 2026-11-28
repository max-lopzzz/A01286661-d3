"""Genera diagrama_agente.png: diagrama del agente que aprende (Q-Learning)."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(13, 7.6))
ax.set_xlim(0, 13); ax.set_ylim(0, 7.6); ax.axis("off")


def caja(x, y, w, h, texto, color, fs=9.2, bold_first=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=color, ec="#333"))
    lineas = texto.split("\n")
    ax.text(x + w / 2, y + h - 0.22, lineas[0], ha="center", va="top", fontsize=fs + 0.6,
            fontweight="bold" if bold_first else "normal")
    if len(lineas) > 1:
        ax.text(x + w / 2, y + h - 0.55, "\n".join(lineas[1:]), ha="center", va="top", fontsize=fs)


def flecha(x1, y1, x2, y2, texto=None, tx=0, ty=0.12, color="#222"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.6, color=color))
    if texto:
        ax.text((x1 + x2) / 2 + tx, (y1 + y2) / 2 + ty, texto, ha="center", fontsize=8.3, style="italic")


# Marco del agente
ax.add_patch(FancyBboxPatch((0.25, 0.25), 8.9, 7.1, boxstyle="round,pad=0.05", fc="#f4f6fb", ec="#333", ls="--"))
ax.text(0.45, 7.05, "AGENTE QUE APRENDE (Q-Learning tabular)", fontsize=11.5, fontweight="bold")

# Estándar de desempeño (fuera del agente, arriba)
ax.text(4.6, 7.42, "Estándar de desempeño: recompensas  −1 paso · −10 choque · +10 meta",
        ha="center", fontsize=9, bbox=dict(boxstyle="round", fc="#fff4d6", ec="#b58900"))

caja(6.55, 5.35, 2.4, 1.35, "Sensores\nposición actual (x, y)\nrecompensa r del\núltimo paso", "#cfe0ff")
caja(0.55, 5.35, 4.9, 1.35,
     "Crítico\ncompara lo que pasó con el estándar:\nerror TD  δ = r + γ·max Q(s',a') − Q(s,a)\nAmbiente.paso() da r · actualizar() calcula δ", "#ffd6d6")
caja(0.55, 3.05, 4.9, 1.75,
     "Elemento de aprendizaje\nQ(s,a) ← Q(s,a) + α·δ\nα = 0.9, γ = 0.95\nAgenteQ.actualizar()\nconocimiento: tabla Q (celdas × 4 acciones)", "#ffe9b3")
caja(6.0, 3.05, 2.95, 1.75,
     "Generador de problemas\nε-greedy: con prob. ε\nacción al azar (explorar)\nε: 1.0 → 0.05 (decae)\nelegir_accion(), epsilon_en()", "#e3d7ff")
caja(0.55, 0.65, 4.9, 1.75,
     "Elemento de desempeño\nelige la acción con mayor Q(s,a)\n(argmax; empates: orden fijo)\nmejor_accion(), ruta_greedy()\nruta aprendida → JSON", "#d9f2e3")
caja(6.0, 0.65, 2.95, 1.75, "Actuadores\nmoverse ↑ ↓ ← →\nAmbiente.paso(acción)\n(si choca, no se mueve)", "#cfe0ff")

# Ambiente
caja(10.0, 0.65, 2.7, 6.05,
     "AMBIENTE\n(simulado con el JSON\ndel TestBed)\n\nGrid N×M\nobstáculos y meta\n(el agente NO los ve)\n\n4 direcciones\n1 celda por paso\n\nEpisodio: start →\ngoal o límite\nde pasos", "#d8f0d8", fs=9.5)

flecha(5.15, 7.28, 5.15, 6.72)                     # estándar -> crítico
flecha(10.0, 6.0, 8.97, 6.0, "estado s', r", ty=0.15)
flecha(6.55, 6.0, 5.47, 6.0)                       # sensores -> crítico
flecha(3.0, 5.35, 3.0, 4.82, "δ (retroalimentación)", tx=1.05, ty=-0.05)
flecha(5.47, 3.6, 6.0, 3.6)                         # aprendizaje -> generador (metas de aprendizaje)
ax.text(5.73, 3.75, "metas de\naprendizaje", ha="center", fontsize=7.5, style="italic")
flecha(3.0, 3.05, 3.0, 2.42, "cambios en la tabla Q", tx=0.95, ty=-0.05)
flecha(7.47, 3.05, 7.47, 2.42, "acción\nexploratoria", tx=0.6, ty=-0.12)
flecha(5.47, 1.5, 6.0, 1.5)                         # desempeño -> actuadores
flecha(8.97, 1.5, 10.0, 1.5, "acción a", ty=0.15)
flecha(3.0, 2.42, 3.0, 3.03, color="#888")          # desempeño usa el conocimiento (doble sentido)

plt.tight_layout()
plt.savefig("diagrama_agente.png", dpi=150)
