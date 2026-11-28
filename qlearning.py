"""
Desafío 3 — Agente que aprende con Q-Learning tabular.

El programa lee el JSON del laberinto del TestBed SOLO para simular el ambiente.
El agente no ve ese mapa: en cada paso únicamente sabe en qué celda está, qué
acciones puede intentar y la recompensa que recibió.

Salidas (por defecto en resultados/<laberinto>/):
  resultado_qlearning.json   resultado para subir al TestBed
  entrenamiento.csv          una fila por episodio (curva de aprendizaje)
  tabla_q.json               tabla Q para recargarla sin reentrenar

Uso:
  python qlearning.py laberintos/laberinto_Facil.json
  python qlearning.py laberintos/laberinto_Facil.json --semilla 7 --episodios 3000
  python qlearning.py laberintos/laberinto_Facil.json --cargar resultados/laberinto_Facil/tabla_q.json
"""

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

Pos = Tuple[int, int]

# Acciones: índice -> (nombre, dx, dy). El orden también es el desempate del argmax.
ACCIONES: List[Tuple[str, int, int]] = [
    ("arriba", 0, -1),
    ("abajo", 0, 1),
    ("izquierda", -1, 0),
    ("derecha", 1, 0),
]


# ======================================================================= ambiente


class Ambiente:
    """Simula el laberinto. El agente solo interactúa con él a través de reset() y paso()."""

    def __init__(self, ancho: int, alto: int, obstaculos, start: Pos, goal: Pos,
                 r_paso: float = -1.0, r_choque: float = -10.0, r_meta: float = 10.0):
        self.ancho, self.alto = ancho, alto
        self.obstaculos = set(obstaculos)
        self.start, self.goal = start, goal
        self.r_paso, self.r_choque, self.r_meta = r_paso, r_choque, r_meta
        self.pos = start

    @classmethod
    def desde_json(cls, ruta: Path, **recompensas) -> "Ambiente":
        with open(ruta, encoding="utf-8") as f:
            d = json.load(f)
        try:
            amb = cls(
                int(d["gridSize"]["x"]), int(d["gridSize"]["y"]),
                {(int(o["x"]), int(o["y"])) for o in d.get("obstaculos", [])},
                (int(d["start"]["x"]), int(d["start"]["y"])),
                (int(d["goal"]["x"]), int(d["goal"]["y"])),
                **recompensas,
            )
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"El JSON no tiene el formato del TestBed: {e}") from e
        for nombre, p in (("start", amb.start), ("goal", amb.goal)):
            if not amb._libre(p):
                raise ValueError(f"{nombre} {p} está fuera del grid o sobre un obstáculo")
        return amb

    def _libre(self, p: Pos) -> bool:
        return 0 <= p[0] < self.ancho and 0 <= p[1] < self.alto and p not in self.obstaculos

    def reset(self) -> Pos:
        self.pos = self.start
        return self.pos

    def paso(self, accion: int) -> Tuple[Pos, float, bool]:
        """Aplica la acción. Devuelve (nuevo_estado, recompensa, terminó)."""
        _, dx, dy = ACCIONES[accion]
        destino = (self.pos[0] + dx, self.pos[1] + dy)
        if not self._libre(destino):              # obstáculo o fuera del mapa: no se mueve
            return self.pos, self.r_choque, False
        self.pos = destino
        if destino == self.goal:
            return destino, self.r_meta, True
        return destino, self.r_paso, False


# ======================================================================= agente


class AgenteQ:
    """Q-Learning tabular con política ε-greedy."""

    def __init__(self, ancho: int, alto: int, alpha: float, gamma: float, rng: random.Random):
        # Tabla Q: un valor por celda y por cada una de las 4 acciones, inicializada en 0.
        self.q: Dict[Pos, List[float]] = {
            (x, y): [0.0] * len(ACCIONES) for x in range(ancho) for y in range(alto)
        }
        self.alpha, self.gamma, self.rng = alpha, gamma, rng

    # --- elemento de desempeño
    def mejor_accion(self, s: Pos) -> int:
        """argmax determinista: ante empate gana la primera acción en el orden de ACCIONES."""
        valores = self.q[s]
        return max(range(len(valores)), key=lambda a: (valores[a], -a))

    # --- generador de problemas
    def elegir_accion(self, s: Pos, epsilon: float) -> int:
        """ε-greedy: con probabilidad ε explora al azar; si no, explota. Empates se rompen al azar."""
        if self.rng.random() < epsilon:
            return self.rng.randrange(len(ACCIONES))
        valores = self.q[s]
        m = max(valores)
        return self.rng.choice([a for a, v in enumerate(valores) if v == m])

    # --- elemento de aprendizaje
    def actualizar(self, s: Pos, a: int, r: float, s2: Pos, termino: bool) -> None:
        """Q(s,a) ← Q(s,a) + α [ r + γ · max_a' Q(s',a') − Q(s,a) ]   (sin término futuro si s' es meta)."""
        futuro = 0.0 if termino else max(self.q[s2])
        self.q[s][a] += self.alpha * (r + self.gamma * futuro - self.q[s][a])


def ruta_greedy(agente: AgenteQ, amb: Ambiente, max_pasos: int) -> Tuple[List[Pos], bool]:
    """Recorre desde start eligiendo siempre argmax Q (sin explorar).
    Se detiene al llegar, al repetir un estado (ciclo: con política determinista nunca saldría) o al exceder max_pasos."""
    s = amb.reset()
    ruta, vistos = [s], {s}
    for _ in range(max_pasos):
        s, _, termino = amb.paso(agente.mejor_accion(s))
        if termino:
            ruta.append(s)
            return ruta, True
        if s in vistos:            # incluye chocar (se queda en la misma celda)
            return ruta, False
        ruta.append(s)
        vistos.add(s)
    return ruta, False


# ======================================================================= entrenamiento


def epsilon_en(ep: int, cfg: dict) -> float:
    """Decaimiento exponencial de ε por episodio, con piso eps_min."""
    return max(cfg["eps_min"], cfg["eps_inicial"] * (cfg["eps_decaimiento"] ** ep))


def entrenar(amb: Ambiente, cfg: dict, verbose: bool = True):
    rng = random.Random(cfg["semilla"])
    agente = AgenteQ(amb.ancho, amb.alto, cfg["alpha"], cfg["gamma"], rng)
    filas = []
    primera_visita: Dict[Pos, None] = {}           # dict mantiene el orden de inserción
    max_eval = amb.ancho * amb.alto

    for ep in range(1, cfg["episodios"] + 1):
        eps = epsilon_en(ep - 1, cfg)
        s = amb.reset()
        primera_visita.setdefault(s, None)
        total, pasos, choques, llego = 0.0, 0, 0, False
        while pasos < cfg["max_pasos"]:
            a = agente.elegir_accion(s, eps)
            s2, r, termino = amb.paso(a)
            agente.actualizar(s, a, r, s2, termino)
            primera_visita.setdefault(s2, None)
            total += r
            pasos += 1
            choques += r == amb.r_choque
            s = s2
            if termino:
                llego = True
                break

        # Evaluación greedy después del episodio (no modifica Q): sirve para medir convergencia.
        ruta, ok = ruta_greedy(agente, amb, max_eval)
        filas.append({
            "episodio": ep, "pasos": pasos, "recompensa_total": round(total, 4),
            "llego_meta": int(llego), "choques": choques, "epsilon": round(eps, 5),
            "pasos_greedy": len(ruta) - 1 if ok else "", "greedy_llega": int(ok),
        })
        if verbose and (ep % max(1, cfg["episodios"] // 10) == 0 or ep == 1):
            g = f"{len(ruta) - 1} pasos" if ok else "no llega"
            print(f"  episodio {ep:>5}  ε={eps:.3f}  pasos={pasos:>5}  recompensa={total:>9.1f}  "
                  f"meta={'sí' if llego else 'no'}  ruta greedy: {g}")

    return agente, filas, list(primera_visita)


def episodio_convergencia(filas: List[dict]) -> Optional[int]:
    """Primer episodio a partir del cual la ruta greedy llega a la meta y ya no cambia de longitud."""
    if not filas or not filas[-1]["greedy_llega"]:
        return None
    final = filas[-1]["pasos_greedy"]
    conv = filas[-1]["episodio"]
    for f in reversed(filas):
        if f["greedy_llega"] and f["pasos_greedy"] == final:
            conv = f["episodio"]
        else:
            break
    return conv


# ======================================================================= tabla Q (guardar / cargar)


def guardar_tabla_q(ruta: Path, agente: AgenteQ, amb: Ambiente, cfg: dict, nodos: List[Pos]) -> None:
    datos = {
        "acciones": [n for n, _, _ in ACCIONES],
        "gridSize": {"x": amb.ancho, "y": amb.alto},
        "start": {"x": amb.start[0], "y": amb.start[1]},
        "goal": {"x": amb.goal[0], "y": amb.goal[1]},
        "hiperparametros": cfg,
        "celdasVisitadas": a_xy(nodos),        # orden de primera visita en el entrenamiento
        # valores sin redondear: redondear puede cambiar empates del argmax y por lo tanto la ruta
        "q": [{"x": x, "y": y, "valores": agente.q[(x, y)]}
              for (x, y) in sorted(agente.q, key=lambda p: (p[1], p[0]))],
    }
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(datos, f, ensure_ascii=False, indent=1)


def cargar_tabla_q(ruta: Path, amb: Ambiente) -> Tuple[AgenteQ, List[Pos]]:
    with open(ruta, encoding="utf-8") as f:
        datos = json.load(f)
    if (datos["gridSize"]["x"], datos["gridSize"]["y"]) != (amb.ancho, amb.alto):
        raise ValueError("La tabla Q es de un laberinto de otro tamaño")
    agente = AgenteQ(amb.ancho, amb.alto, 0.0, 0.0, random.Random(0))
    for celda in datos["q"]:
        agente.q[(celda["x"], celda["y"])] = [float(v) for v in celda["valores"]]
    nodos = [(c["x"], c["y"]) for c in datos.get("celdasVisitadas", [])]
    return agente, nodos


# ======================================================================= salida


def a_xy(celdas: List[Pos]) -> List[dict]:
    return [{"x": x, "y": y} for x, y in celdas]


def escribir_csv(ruta: Path, filas: List[dict]) -> None:
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)


def config_por_defecto(amb: Ambiente) -> dict:
    celdas = amb.ancho * amb.alto
    return {
        "alpha": 0.9,
        "gamma": 0.95,
        "eps_inicial": 1.0,
        "eps_min": 0.05,
        "eps_decaimiento": None,      # se calcula para llegar a eps_min al ~60 % de los episodios
        "episodios": max(500, 4 * celdas),
        "max_pasos": 4 * celdas,
        "semilla": 42,
        "recompensas": {"paso": amb.r_paso, "choque": amb.r_choque, "meta": amb.r_meta},
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Q-Learning tabular para laberintos del TestBed")
    p.add_argument("laberinto", type=Path)
    p.add_argument("--salida", type=Path, default=None, help="carpeta de salida (default resultados/<laberinto>)")
    p.add_argument("--cargar", type=Path, default=None, help="tabla_q.json: genera la ruta sin reentrenar")
    p.add_argument("--semilla", type=int)
    p.add_argument("--episodios", type=int)
    p.add_argument("--max-pasos", type=int)
    p.add_argument("--alpha", type=float)
    p.add_argument("--gamma", type=float)
    p.add_argument("--eps-inicial", type=float)
    p.add_argument("--eps-min", type=float)
    p.add_argument("--eps-decaimiento", type=float)
    p.add_argument("--r-paso", type=float, default=-1.0)
    p.add_argument("--r-choque", type=float, default=-10.0)
    p.add_argument("--r-meta", type=float, default=10.0)
    p.add_argument("-q", "--silencioso", action="store_true")
    args = p.parse_args()

    try:
        amb = Ambiente.desde_json(args.laberinto, r_paso=args.r_paso, r_choque=args.r_choque, r_meta=args.r_meta)
    except (OSError, json.JSONDecodeError, ValueError) as e:
        print(f"ERROR al leer el laberinto: {e}", file=sys.stderr)
        return 2

    salida = args.salida or Path("resultados") / args.laberinto.stem
    salida.mkdir(parents=True, exist_ok=True)
    print(f"Laberinto: {args.laberinto}  ({amb.ancho}x{amb.alto}, {len(amb.obstaculos)} obstáculos)  "
          f"start={amb.start} goal={amb.goal}")

    t0 = time.perf_counter()
    if args.cargar:
        # ---------- modo recarga: sin entrenamiento
        agente, nodos = cargar_tabla_q(args.cargar, amb)
        ruta, ok = ruta_greedy(agente, amb, amb.ancho * amb.alto)
        tiempo = time.perf_counter() - t0
        nodos = nodos or ruta
        print(f"Tabla Q cargada de {args.cargar} (sin reentrenar).")
    else:
        # ---------- modo entrenamiento
        cfg = config_por_defecto(amb)
        for k in ("semilla", "episodios", "max_pasos", "alpha", "gamma", "eps_inicial", "eps_min", "eps_decaimiento"):
            v = getattr(args, k)
            if v is not None:
                cfg[k] = v
        if cfg["eps_decaimiento"] is None:
            cfg["eps_decaimiento"] = round(
                math.exp(math.log(cfg["eps_min"] / cfg["eps_inicial"]) / (0.6 * cfg["episodios"])), 6)
        print("Hiperparámetros: " + ", ".join(f"{k}={v}" for k, v in cfg.items() if k != "recompensas")
              + f", recompensas={cfg['recompensas']}")

        agente, filas, nodos = entrenar(amb, cfg, verbose=not args.silencioso)
        ruta, ok = ruta_greedy(agente, amb, amb.ancho * amb.alto)
        tiempo = time.perf_counter() - t0       # entrenamiento + recorrido final

        escribir_csv(salida / "entrenamiento.csv", filas)
        guardar_tabla_q(salida / "tabla_q.json", agente, amb, cfg, nodos)
        exitos = sum(f["llego_meta"] for f in filas)
        conv = episodio_convergencia(filas)
        print(f"\nEpisodios que llegaron a la meta: {exitos}/{len(filas)}")
        print(f"Converge (ruta greedy estable) desde el episodio: {conv if conv else 'no convergió'}")
        print(f"Celdas distintas visitadas en el entrenamiento: {len(nodos)}")
        print(f"Guardado: {salida / 'entrenamiento.csv'}, {salida / 'tabla_q.json'}")

    if not ok:
        print(f"\n*** La ruta aprendida NO llega a la meta (se cicla o choca en {ruta[-1]}). ***")
        print("El agente no aprendió lo suficiente: entrena más episodios o ajusta los hiperparámetros.")
        print("No se generó el JSON de resultado (el TestBed lo rechazaría).")
        return 1

    resultado = {
        "algoritmo": "Q-Learning",
        "ruta": a_xy(ruta),
        "pasos": len(ruta) - 1,
        "nodosExplorados": a_xy(nodos),
        "tiempoMeta": round(tiempo, 6),
        "tiempoRecolectables": 0,
    }
    with open(salida / "resultado_qlearning.json", "w", encoding="utf-8") as f:
        json.dump(resultado, f, ensure_ascii=False, indent=2)

    print(f"\nRuta aprendida: {resultado['pasos']} pasos   nodosExplorados: {len(nodos)}   tiempo: {tiempo:.3f} s")
    print(f"Resultado para el TestBed: {salida / 'resultado_qlearning.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
