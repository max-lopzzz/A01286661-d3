# Desafío 3 — Agente con Q-Learning

**Hannia Mabel López Montaño — A01286661**

Agente que **aprende** a llegar de `start` a `goal` con Q-Learning tabular. El programa lee el JSON del
laberinto del TestBed solo para simular el ambiente; el agente únicamente conoce su celda y la recompensa
de cada acción. Diseño, experimentos y reflexión: [DISENO.md](DISENO.md) / [DISENO.pdf](DISENO.pdf).

## Requisitos

Python ≥ 3.8. El agente no usa librerías externas; `matplotlib` solo hace falta para las gráficas.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Entrenar

```bash
python qlearning.py laberintos/laberinto_Facil.json
python qlearning.py laberintos/laberinto_Medio.json
python qlearning.py laberintos/laberinto_Dificil.json
```

Cada corrida escribe en `resultados/<laberinto>/`:

| Archivo | Contenido |
|---|---|
| `resultado_qlearning.json` | Resultado para subir al TestBed (`algoritmo`, `ruta`, `pasos`, `nodosExplorados`, `tiempoMeta`, `tiempoRecolectables`) |
| `entrenamiento.csv` | Una fila por episodio: `episodio, pasos, recompensa_total, llego_meta, choques, epsilon, pasos_greedy, greedy_llega` |
| `tabla_q.json` | Tabla Q (valor por celda y acción), hiperparámetros y celdas visitadas |

Si la ruta aprendida no llega a la meta (se cicla o choca), el programa lo avisa, **no** escribe el JSON de
resultado y termina con código 1.

### Hiperparámetros (todos opcionales)

| Opción | Default | |
|---|---|---|
| `--semilla` | 42 | misma semilla → mismo resultado |
| `--alpha` | 0.9 | tasa de aprendizaje |
| `--gamma` | 0.95 | descuento |
| `--eps-inicial` / `--eps-min` | 1.0 / 0.05 | exploración ε-greedy |
| `--eps-decaimiento` | se calcula para llegar a `eps-min` al 60 % de los episodios | factor por episodio |
| `--episodios` | `max(500, 4 × celdas)` | |
| `--max-pasos` | `4 × celdas` | límite de pasos por episodio |
| `--r-paso` / `--r-choque` / `--r-meta` | −1 / −10 / +10 | recompensas |
| `--salida` | `resultados/<laberinto>` | carpeta de salida |

Ejemplo: `python qlearning.py laberintos/laberinto_Medio.json --semilla 7 --alpha 0.5`

## Recargar la tabla Q sin reentrenar

```bash
python qlearning.py laberintos/laberinto_Medio.json --cargar resultados/laberinto_Medio/tabla_q.json --salida recargado/
```

Genera la misma ruta (y el mismo `resultado_qlearning.json`, salvo el tiempo) sin entrenar.

## Experimentos y gráficas

```bash
python experimentos.py --semillas 10   # repeticiones + variantes de α y recompensas -> experimentos/
python graficar.py                     # curvas de aprendizaje y boxplots -> graficas/
```

## Archivos

- `qlearning.py` — ambiente simulado + agente Q-Learning (entrenar, guardar/cargar tabla Q, ruta greedy).
- `astar.py` — A\* del Desafío 2, para comparar.
- `experimentos.py` — repeticiones con semillas y comparación contra A\*.
- `graficar.py` — curvas de aprendizaje y gráficas de los experimentos.
- `diagrama_agente.py` / `diagrama_agente.png` — diagrama del agente que aprende.
- `laberintos/` — laberintos asignados (Fácil 8×8, Medio 15×15, Difícil 25×25).
- `resultados/` — JSON de resultado, `entrenamiento.csv` y `tabla_q.json` de cada laberinto.
- `experimentos/` — `repeticiones.csv` (una fila por corrida) y `resumen.md`.
- `graficas/` — curvas y boxplots usados en el documento.
- `capturas/` — capturas del Visualizador del TestBed.
- `video.mov` — video: entrenamiento, resultado en el TestBed y comparación contra las referencias.
