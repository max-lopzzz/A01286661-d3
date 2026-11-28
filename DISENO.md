# Desafío 3 — Agente que aprende con Q-Learning

**Alumna:** Hannia Mabel López Montaño  
**Matrícula:** A01286661

## 0. Descripción del problema

El agente debe ir de `start` a `goal` en los mismos laberintos del Desafío 2 (**Fácil 8×8**, **Medio 15×15** y **Difícil 25×25**), pero ahora **no conoce el mapa**: no sabe dónde están los obstáculos ni dónde está la meta. Aprende probando movimientos y recibiendo recompensas durante muchos episodios. Al final del entrenamiento recorre el laberinto desde `start` eligiendo siempre la acción con mayor valor Q, y ese recorrido es la **ruta aprendida** que se sube al TestBed.

El programa (`qlearning.py`) sí lee el JSON del laberinto, pero solo para **simular el ambiente** (clase `Ambiente`). El agente (clase `AgenteQ`) nunca ve ese mapa: solo recibe su celda y la recompensa de cada acción.

Convenciones iguales al Desafío 2: `x` = columna, `y` = fila, desde 0, origen arriba a la izquierda, 4 direcciones, una celda por paso.

### PEAS

| Componente | Agente Q-Learning |
|---|---|
| **P**erformance | Recompensa acumulada (−1 por paso, −10 por choque, +10 en la meta); a fin de cuentas: llegar a la meta con la ruta más corta y aprender en pocos episodios |
| **E**nvironment | Grid N×M con obstáculos fijos, `start` y `goal`, simulado a partir del JSON del TestBed |
| **A**ctuators | Moverse arriba, abajo, izquierda, derecha (si choca, se queda en su celda) |
| **S**ensors | Su posición `(x, y)` y la recompensa recibida después de cada acción |

---

## 1. Ambiente: las 6 variables

| # | Variable | Clasificación | Justificación |
|---|---|---|---|
| 1 | Observable / parcialmente observable | **Parcialmente observable** respecto al mapa (aunque el *estado* sí es completamente observable) | El agente conoce su celda exacta en cada paso —y para Q-Learning eso es todo el estado que necesita (la dinámica es Markoviana: el siguiente estado solo depende de `(x, y)` y la acción)—, pero no ve los obstáculos ni la meta: los descubre solo a través de las recompensas (−10 al chocar, +10 al llegar). |
| 2 | Determinista / estocástico | **Determinista** (el ambiente); el agente explora de forma aleatoria | La misma acción en la misma celda siempre da el mismo resultado y la misma recompensa. La aleatoriedad está en la política ε-greedy del agente, no en el ambiente. Que sea determinista es lo que permite usar α alto (0.9). |
| 3 | Episódico / secuencial | **Secuencial** dentro de cada episodio, y el entrenamiento es una **serie de episodios** | Cada movimiento cambia la posición y condiciona lo que sigue; la recompensa de llegar se propaga hacia atrás por toda la secuencia (eso hace γ). Los episodios son independientes entre sí en el ambiente (siempre empiezan en `start`), pero **no** para el agente: lo aprendido en uno (la tabla Q) se conserva en el siguiente. |
| 4 | Estático / dinámico | **Estático** | Obstáculos, meta y recompensas no cambian ni durante un episodio ni entre episodios. Si cambiaran, la tabla Q aprendida dejaría de servir. |
| 5 | Discreto / continuo | **Discreto** | Estados finitos (64, 225 y 625 celdas), 4 acciones, tiempo en pasos. Por eso alcanza con una **tabla** Q de `celdas × 4`. |
| 6 | Un agente / multiagente | **Un agente** | Solo un agente aprende y se mueve en el laberinto. |

Extra: el ambiente es **desconocido** para el agente (no conoce el modelo de transición ni el mapa) y por eso tiene que aprender por prueba y error.

### Comparación con los desafíos 1 y 2

| Variable | D1 Robotito | D2 A\* | D3 Q-Learning |
|---|---|---|---|
| Observabilidad | Parcial: solo `choque` y `en_meta` | **Total**: recibe todo el mapa | Parcial: conoce su celda y la recompensa, no el mapa |
| Conocido / desconocido | Desconocido | Conocido | Desconocido, pero recibe **recompensas** |
| Determinista | Ambiente sí; agente aleatorio | Todo determinista | Ambiente sí; agente aleatorio al explorar, determinista al final (argmax) |
| Episódico / secuencial | Secuencial (decide sin memoria) | Secuencial (planea toda la secuencia) | Secuencial + **muchos episodios** con memoria entre ellos |
| Estático, discreto, un agente | Igual | Igual | Igual |

**¿Qué cambió?** Respecto al D2 se pierde la observabilidad total del mapa: el agente vuelve a estar "a ciegas" como el robotito. La diferencia con el robotito es doble: (1) **sabe en qué celda está** (estado completo) y (2) recibe una **señal de recompensa** que le dice qué tan buena fue cada acción. Con eso puede **recordar** (tabla Q) y **mejorar entre episodios**, cosa que el robotito no podía porque no tenía memoria ni retroalimentación. A cambio, ya no puede planear de antemano como A\*: necesita cientos o miles de episodios de práctica.

---

## 2. Percepciones, estados, acciones y recompensas

**Qué percibe en cada paso:** después de cada acción el ambiente le devuelve `(s', r, terminó)`:

- `s'` = su nueva celda `(x, y)` (o la misma si chocó),
- `r` = la recompensa de esa acción,
- `terminó` = si llegó a la meta (fin del episodio).

No percibe: los obstáculos, la meta, la distancia a la meta ni el tamaño del mapa.

| Concepto | En mi diseño |
|---|---|
| **Estado** `s` | La celda del agente `(x, y)`. Hay `ancho × alto` estados (incluí también las celdas de obstáculo en la tabla para que sea "un valor por celda", aunque el agente nunca las visita). |
| **Acción** `a` | Una de 4: `arriba (0,−1)`, `abajo (0,+1)`, `izquierda (−1,0)`, `derecha (+1,0)`. Siempre se pueden *intentar* las 4; si la celda destino es obstáculo o está fuera del mapa, el agente no se mueve. |
| **Recompensa** `r` | Un número que el ambiente da después de cada acción: |

| Lo que pasa | Recompensa | Por qué |
|---|---|---|
| Se mueve a una celda libre | **−1** | Cada paso cuesta: maximizar la recompensa = minimizar pasos → incentiva rutas cortas. |
| Intenta entrar a un obstáculo o salir del mapa (no se mueve) | **−10** | Chocar es peor que caminar: además de no avanzar, se castiga, así el agente aprende rápido a no intentar esas acciones. |
| Llega a la meta (termina el episodio) | **+10** | Premio por llegar; como es el único valor positivo, la meta "atrae" los valores Q hacia ella. |

Usé las recompensas mínimas del enunciado sin cambiarlas. En la sección 5 las comparo contra las del Q-Learning de referencia del TestBed (−1 / sin castigo / +100).

---

## 3. Tipo de agente y diagrama

### Tipo: **agente que aprende** (*learning agent*)

- **No tiene conocimiento previo** del ambiente: la tabla Q empieza en 0 para todo.
- **Mejora con la experiencia**: después de cada acción ajusta Q(s,a) según la recompensa recibida, y su desempeño (pasos por episodio) mejora de cientos/miles de pasos a la ruta óptima (ver curvas en la sección 5).
- Tiene los 4 componentes del agente que aprende: elemento de desempeño, crítico, elemento de aprendizaje y generador de problemas.
- Es *model-free*: no aprende un mapa ni un modelo de transición, aprende directamente el valor de cada acción en cada celda. Una vez entrenado, su elemento de desempeño se comporta como un **agente basado en utilidad**: elige la acción de mayor valor esperado.

### Diagrama del agente que aprende

![Diagrama del agente que aprende](diagrama_agente.png)

| Componente | Qué hace | Dónde está en el código (`qlearning.py`) |
|---|---|---|
| **Ambiente** | Simula el laberinto con el JSON; responde a cada acción con nuevo estado y recompensa | clase `Ambiente`: `reset()`, `paso(accion)` |
| **Sensores** | Reciben la celda `(x, y)` y la recompensa `r` | valores de retorno de `Ambiente.reset()` / `Ambiente.paso()` |
| **Estándar de desempeño** | Fijo, externo al agente: las recompensas −1 / −10 / +10 | `Ambiente.r_paso`, `r_choque`, `r_meta` |
| **Crítico** | Juzga qué tan bien le fue respecto al estándar: calcula el error TD `δ = r + γ·max Q(s',a') − Q(s,a)` | la recompensa de `Ambiente.paso()` + el cálculo de `δ` dentro de `AgenteQ.actualizar()` |
| **Elemento de aprendizaje** | Usa δ para mejorar el conocimiento: `Q(s,a) ← Q(s,a) + α·δ` | `AgenteQ.actualizar()`; el conocimiento es `AgenteQ.q` (y se guarda en `tabla_q.json`) |
| **Generador de problemas** | Propone acciones exploratorias para descubrir cosas nuevas (ε-greedy, con ε que decae) | `AgenteQ.elegir_accion()` y `epsilon_en()` |
| **Elemento de desempeño** | Elige la acción con mayor Q (argmax) para actuar | `AgenteQ.mejor_accion()` y `ruta_greedy()` (genera la ruta aprendida) |
| **Actuadores** | Ejecutan el movimiento | `Ambiente.paso(accion)` |

---

## 4. Ecuación e hiperparámetros

### Regla de actualización (Q-Learning)

  **Q(s,a) ← Q(s,a) + α · [ r + γ · max<sub>a'</sub> Q(s',a') − Q(s,a) ]**

- Si `s'` es la meta (estado terminal) el término futuro es 0: `Q(s,a) ← Q(s,a) + α·[r − Q(s,a)]`.
- Si chocó, `s' = s` (se quedó en la misma celda).
- Es *off-policy*: aprende el valor de la política greedy aunque se comporte con ε-greedy.

### Hiperparámetros

| Hiperparámetro | Valor | Justificación |
|---|---|---|
| **α** (tasa de aprendizaje) | **0.9** | El ambiente es **determinista**: la misma acción da siempre la misma recompensa y el mismo estado, así que no hay ruido que promediar y conviene "creerle" casi por completo a la experiencia nueva. En el experimento (sección 5.5) α = 0.9 converge 1.5–1.8× más rápido que α = 0.5 y unas 11–20× más rápido que α = 0.1, con la misma ruta final. En un ambiente estocástico usaría α más bajo. |
| **γ** (descuento) | **0.95** | Debe ser alto para que el +10 de la meta se propague por rutas de hasta 48 pasos; con γ bajo el agente sería "miope". No uso 1.0 para que los valores estén acotados y converjan. Como cada paso cuesta −1, cualquier γ < 1 sigue prefiriendo la ruta más corta. |
| **ε inicial** | **1.0** | Al principio no sabe nada: 100 % exploración. |
| **ε mínimo** | **0.05** | Siempre queda un 5 % de exploración para no quedarse con una ruta subóptima. |
| **Decaimiento de ε** | exponencial por episodio, `ε = max(0.05, 1.0 · d^episodio)`, con `d` calculado para llegar a 0.05 al **60 %** de los episodios (Fácil d = 0.990064, Medio 0.994468, Difícil 0.998005) | Mucha exploración al inicio, explotación al final; el 40 % final de episodios con ε = 0.05 refina los valores de la ruta que va a usar. |
| **Episodios** | `max(500, 4 × celdas)` → **500 / 900 / 2500** | Escala con el tamaño. Es holgado: la ruta greedy converge antes del episodio 70 en los tres (sección 5.4), pero ε tarda más en decaer y así las curvas muestran el entrenamiento completo. |
| **Máx. pasos por episodio** | `4 × celdas` → **256 / 900 / 2500** | Suficiente para que una caminata casi aleatoria encuentre la meta en los primeros episodios; si se excede, el episodio termina sin llegar (`llego_meta = 0`). |
| **Semilla** | **42** (por defecto, `--semilla`) | Todo lo aleatorio usa un único `random.Random(semilla)`, así que la misma semilla da exactamente el mismo `entrenamiento.csv`, `tabla_q.json` y ruta (verificado comparando los archivos de dos corridas). |
| Inicialización de Q | 0 en todas las celdas y acciones | Lo pide el enunciado. Con recompensas negativas, 0 es "optimista" para acciones nunca probadas, lo que empuja a explorarlas. |
| Desempate del argmax | Durante el entrenamiento: al azar (con la misma semilla). En la ruta final: orden fijo arriba, abajo, izquierda, derecha | Al azar evita sesgos mientras aprende; el orden fijo hace la ruta final determinista. |

### Qué tuve que ajustar

- **α**: empecé con α = 0.5. Funcionaba (ruta óptima en los tres), pero el experimento mostró que con α = 0.9 converge en menos episodios sin perder calidad, así que lo dejé como valor final.
- **Guardar la tabla Q sin redondear**: al principio redondeaba los valores a 6 decimales y la ruta recargada salía distinta en el Medio (había dos rutas óptimas con valores casi iguales y el redondeo cambiaba el empate). Ahora se guardan con precisión completa y la ruta recargada es idéntica.
- **Ruta que no llega**: si se entrena muy poco (p. ej. `--episodios 3` en el Difícil), la ruta greedy se cicla; el programa lo detecta (repite una celda o choca), avisa y no genera el JSON.

---

## 5. Experimentación: Q-Learning vs. A\*

### 5.1 Variables

**Independientes (las que cambio):**

| Variable | Valores | Por qué importa |
|---|---|---|
| **Densidad de obstáculos** | 10 %, 20 %, 30 % | Más obstáculos = más choques que aprender y rutas con más rodeos. A A\* casi no le afecta; a Q-Learning le cuesta más episodios. |
| **Distancia start–goal** (Manhattan, relativa al grid) | corta (25 %), media (50 %), larga (100 %) | La recompensa de la meta se tiene que propagar más lejos: Q-Learning necesita más episodios; A\* explora más nodos. |
| **α (tasa de aprendizaje)** | 0.1, 0.5, 0.9 | Hiperparámetro que más afecta la velocidad de convergencia (solo aplica a Q-Learning). |
| **Tipo de recompensas** (*reward shaping*) | propias (−1/−10/+10) vs. TestBed (−1/sin castigo/+100) | Para medir el efecto de castigar choques y del tamaño del premio. |
| *(control)* tamaño del grid | 15×15 fijo en el experimento principal (8×8 y 25×25 de los asignados como extremos) | Se fija para no multiplicar combinaciones. |

**Dependientes (las que mido):**

| Variable | Definición |
|---|---|
| **% de éxito** | % de semillas cuya ruta aprendida llega a la meta (A\*: siempre 100 % si hay ruta). |
| **Pasos de la ruta final** y **razón de optimalidad** | `pasos / pasos_A*` (1.0 = óptimo). |
| **Episodios para converger** | Primer episodio a partir del cual la ruta greedy llega a la meta y ya no cambia de longitud. |
| **% de episodios que llegan** | Durante el entrenamiento (incluye exploración). |
| **Choques en el entrenamiento** | Total de acciones que chocaron. |
| **Nodos explorados** | A\*: nodos sacados de la lista abierta. Q-Learning: celdas distintas visitadas en todo el entrenamiento. |
| **Tiempo** | A\*: planeación. Q-Learning: entrenamiento + recorrido final. |

### 5.2 Número de experimentos (combinatoria)

- **Ambiente:** 3 densidades × 3 distancias = **9 condiciones**, con **3 laberintos distintos** por condición (generados con semilla, solo si existe ruta) → **27 laberintos**. Uno solo por condición no basta porque el resultado depende mucho de la forma del laberinto.
- **Configuraciones de Q-Learning:** 3 valores de α × 2 tipos de recompensa = **6 configuraciones**.
- **Repeticiones:**
  - **A\***: determinista → **1 corrida** por laberinto para pasos y nodos (más ~30 repeticiones solo para medir tiempo y reportar la mediana) → 27 corridas.
  - **Q-Learning**: depende de la semilla (exploración y desempates) → **10 semillas** por combinación. Con 10 semillas puedo reportar media ± desviación estándar y el % de éxito con resolución de 10 %. En mis datos la desviación de los episodios para converger es ~10–25 % de la media, así que 10 semillas dan un error estándar de ~3–8 %, suficiente para distinguir las configuraciones (las diferencias entre α son de 2× a 20×).
- **Total:** Q-Learning = 27 laberintos × 6 configuraciones × 10 semillas = **1 620 entrenamientos**; A\* = **27** corridas. Con ~0.1–1 s por entrenamiento, el experimento completo toma unos minutos y se automatiza con `experimentos.py`.
- Para el Desafío 4 se agrega el robotito (≥ 30 corridas por laberinto porque es aleatorio y sin memoria: 27 × 30 = 810 corridas) y BFS/Dijkstra (deterministas, 1 corrida cada uno).

### 5.3 Diseño del experimento

1. **Configurar el ambiente:** un script genera los 27 laberintos de 15×15 con la semilla del laberinto, coloca obstáculos al azar hasta la densidad pedida, elige `start` y `goal` a la distancia pedida y los descarta si BFS no encuentra ruta. Se guardan en formato JSON del TestBed.
2. **Óptimo de referencia:** correr A\* en cada laberinto (pasos óptimos y nodos).
3. **Entrenar Q-Learning:** para cada laberinto × configuración × semilla (1–10), entrenar con los mismos episodios y máximo de pasos (función del tamaño) y guardar el `entrenamiento.csv` de cada corrida.
4. **Medir:** de cada corrida, extraer ruta final (llega/no, pasos), episodios para converger, % de episodios que llegan, choques, celdas visitadas y tiempo.
5. **Registrar:** una fila por corrida en `experimentos/repeticiones.csv` con columnas `laberinto, experimento, variante, semilla, llega, pasos_final, ep_convergencia, pct_episodios_meta, choques_totales, pasos_totales, nodos, tiempo_s, episodios, alpha`, más el `resumen.md` con media ± desviación por grupo. Las tablas Q se guardan para reutilizarlas en el D4.
6. **Analizar:** tablas y boxplots por variable; prueba de Kruskal-Wallis para ver si α y las recompensas tienen efecto significativo en los episodios para converger; razón de optimalidad Q-Learning / A\*.
7. **Verificar en el TestBed:** subir una muestra de resultados para confirmar que las rutas son válidas y comparar contra las referencias.

### 5.4 Curvas de aprendizaje

Generadas con `python graficar.py` a partir de `resultados/<laberinto>/entrenamiento.csv` (semilla 42). Las escalas son logarítmicas porque los primeros episodios duran cientos o miles de pasos.

![Curvas de aprendizaje](graficas/curvas_aprendizaje.png)

Zoom a los primeros 200 episodios: en azul los pasos de cada episodio (con exploración ε) y en verde la longitud de la ruta greedy evaluada después de cada episodio (sin explorar):

![Primeros 200 episodios](graficas/curvas_inicio.png)

| Laberinto | Converge (ruta greedy estable) en el episodio | Ruta final | Episodios que llegaron a la meta | Choques en entrenamiento |
|---|---|---|---|---|
| Fácil 8×8 | **13** de 500 | 14 pasos (= A\*) | 495 / 500 | 1 393 |
| Medio 15×15 | **53** de 900 | 28 pasos (= A\*) | 895 / 900 | 5 109 |
| Difícil 25×25 | **66** de 2 500 | 48 pasos (= A\*) | 2 475 / 2 500 | 42 109 |

**Lectura de las curvas:**

- En los primeros episodios (ε ≈ 1) el agente camina casi al azar: llega al límite de pasos (256 / 900 / 2 500) o tarda muchísimo, con recompensas de −700 a −8 000 por tantos choques.
- La **ruta greedy** se vuelve óptima muy pronto (episodios 13, 53 y 66): en un ambiente determinista con α = 0.9 bastan unas pocas llegadas a la meta para que el +10 se propague hacia atrás.
- Los **pasos por episodio** bajan más despacio, porque siguen incluyendo la exploración ε: se estabilizan cerca del óptimo cuando ε llega a 0.05 (≈ episodios 300 / 540 / 1 500). Nunca son exactamente el óptimo porque el 5 % de acciones aleatorias agrega algunos pasos y choques.
- La **recompensa total** sube en espejo: de miles negativos a cerca de `10 − (pasos − 1)` (−3, −17 y −37 en una ruta perfecta).

### 5.5 Repeticiones con semillas distintas

`python experimentos.py --semillas 10` corre la configuración elegida (α = 0.9, recompensas propias) con **10 semillas (1–10)** en los tres laberintos, y además las variantes de α y de recompensas. Datos completos en `experimentos/repeticiones.csv`.

| Laberinto | Agente / configuración | % rutas que llegan | Pasos ruta final | Episodios para converger | % episodios que llegan | Choques en entrenamiento | Nodos | Tiempo (s) |
|---|---|---|---|---|---|---|---|---|
| Fácil | A\* | 100 % | 14 | — | — | 0 | 20 | 0.0001 |
| Fácil | **Q-Learning α=0.9 (elegida)** | **100 %** | **14.0 ± 0.0** | **14.9 ± 3.0** | 98.7 ± 0.3 | 1 311 ± 72 | 54 | 0.040 |
| Fácil | Q-Learning α=0.5 | 100 % | 14.0 ± 0.0 | 26.1 ± 4.3 | 98.6 ± 0.3 | 1 339 ± 65 | 54 | 0.034 |
| Fácil | Q-Learning α=0.1 | 100 % | 14.0 ± 0.0 | 170.0 ± 11.7 | 97.9 ± 0.4 | 1 826 ± 78 | 54 | 0.041 |
| Fácil | Q-Learning α=0.9, recompensas TestBed | 100 % | 14.0 ± 0.0 | 17.3 ± 4.6 | 98.8 ± 0.2 | 12 178 ± 316 | 54 | 0.034 |
| Medio | A\* | 100 % | 28 | — | — | 0 | 68 | 0.0002 |
| Medio | **Q-Learning α=0.9 (elegida)** | **100 %** | **28.0 ± 0.0** | **51.3 ± 14.1** | 98.9 ± 0.3 | 5 636 ± 267 | 181 | 0.135 |
| Medio | Q-Learning α=0.5 | 100 % | 28.0 ± 0.0 | 92.0 ± 8.3 | 98.8 ± 0.2 | 5 988 ± 195 | 181 | 0.138 |
| Medio | Q-Learning α=0.1 | 100 % | 28.0 ± 0.0 | 678.0 ± 61.8 | 98.2 ± 0.3 | 8 962 ± 273 | 181 | 0.196 |
| Medio | Q-Learning α=0.9, recompensas TestBed | 100 % | 28.0 ± 0.0 | 28.2 ± 6.0 | 98.8 ± 0.3 | 51 599 ± 1 651 | 181 | 0.134 |
| Difícil | A\* | 100 % | 48 | — | — | 0 | 132 | 0.0004 |
| Difícil | **Q-Learning α=0.9 (elegida)** | **100 %** | **48.0 ± 0.0** | **88.0 ± 11.3** | 99.0 ± 0.1 | 41 650 ± 945 | 430 | 0.800 |
| Difícil | Q-Learning α=0.5 | 100 % | 48.0 ± 0.0 | 132.0 ± 17.9 | 98.9 ± 0.1 | 44 701 ± 677 | 430 | 1.233 |
| Difícil | Q-Learning α=0.1 | 100 % | 48.0 ± 0.0 | 1 810.7 ± 122.5 | 98.3 ± 0.2 | 70 842 ± 729 | 430 | 1.133 |
| Difícil | Q-Learning α=0.9, recompensas TestBed | 100 % | 48.0 ± 0.0 | 53.2 ± 6.0 | 99.1 ± 0.1 | 284 536 ± 4 785 | 430 | 0.695 |

(media ± desviación estándar sobre 10 semillas; tiempo = promedio)

![Episodios para converger por configuración](graficas/convergencia_variantes.png)

**Resultados:**

- **Éxito y calidad:** con la configuración elegida, las **10 de 10 semillas** llegan a la meta en los tres laberintos y la ruta final **siempre es óptima** (igual a A\*), sin variación entre semillas.
- **Lo que sí varía con la semilla** es cuándo converge (desviación de 3 a 14 episodios) y cuántos choques tiene en el entrenamiento.
- **α:** α = 0.1 necesita entre 11 y 20 veces más episodios que α = 0.9; en un ambiente determinista no hay razón para aprender despacio.
- **Nodos:** Q-Learning termina visitando **todas** las celdas alcanzables (54, 181 y 430) — exactamente las mismas que exploran BFS y Dijkstra para llegar a la esquina opuesta —, contra 20, 68 y 132 de A\*.
- **Tiempo:** A\* es de **400 a 2 000 veces más rápido** (décimas de milisegundo contra décimas de segundo a ~1 s).

### 5.6 Comparación en el TestBed

Subí los tres `resultado_qlearning.json` al TestBed y los comparé en el Visualizador contra el **A\* de referencia** y el **Q-Learning de referencia**:

| Laberinto | Algoritmo | Pasos | Nodos explorados | Tiempo a la meta (s) |
|---|---|---|---|---|
| Fácil 8×8 | **Mi Q-Learning** | 14 | 54 | 0.035 |
| Fácil 8×8 | A\* (referencia) | 14 | 49 | 0.001 |
| Fácil 8×8 | Q-Learning (referencia) | 14 | 54 | 0.034 |
| Medio 15×15 | **Mi Q-Learning** | 28 | 181 | 0.122 |
| Medio 15×15 | A\* (referencia) | 28 | 139 | 0.001 |
| Medio 15×15 | Q-Learning (referencia) | 28 | 181 | 0.070 |
| Difícil 25×25 | **Mi Q-Learning** | 48 | 430 | 0.701 |
| Difícil 25×25 | A\* (referencia) | 48 | 259 | 0.003 |
| Difícil 25×25 | Q-Learning (referencia) | 48 | 430 | 0.134 |

(El tiempo de mi Q-Learning varía un poco entre corridas —0.035 a 0.11 s en el Fácil— porque depende de la carga de la computadora; los pasos, la ruta y los nodos son siempre los mismos con la semilla 42.)

**Diferencias:**

- **Pasos iguales en los tres:** mi Q-Learning aprendió exactamente la longitud óptima que encuentra A\*. Las rutas no son necesariamente las mismas celdas (hay varias rutas óptimas), pero sí igual de cortas.
- **Nodos:** Q-Learning visita **todas** las celdas libres alcanzables (54 de 54 en el Fácil, 181 y 430 en los otros), porque para aprender tiene que explorar a ciegas. A\* de referencia explora 49, 139 y 259: entre 10 % y 40 % menos, y la diferencia crece con el tamaño del laberinto. (Mi A\* del D2 exploraba aún menos —20, 68 y 132— porque desempata los empates en `f` por menor `h`; el de referencia desempata distinto.)
- **Tiempo:** A\* tarda 1–3 ms; Q-Learning de 35 a 700 ms, es decir **35 a 230 veces más** (en el TestBed) porque entrena cientos o miles de episodios antes de poder dar la ruta. A\* solo hace una búsqueda porque ya conoce el mapa.
- **Contra el Q-Learning de referencia:** mismos **pasos** (14, 28, 48) y mismos **nodos** (54, 181, 430) en los tres laberintos: los dos aprendieron la ruta óptima y los dos terminan visitando todas las celdas libres alcanzables, así que en calidad del resultado no hay diferencia. La diferencia está en el **tiempo**: en el Fácil son prácticamente iguales (0.035 vs. 0.034 s), pero el de referencia es 1.7× más rápido en el Medio (0.070 vs. 0.122 s) y 5.2× en el Difícil (0.134 vs. 0.701 s). No conozco su código, pero las causas probables son: (1) entrena **menos episodios** — yo uso 2 500 en el Difícil aunque la ruta greedy ya es estable hacia el episodio 66–90, y además evalúo la ruta greedy después de cada episodio para el CSV —, y (2) sus recompensas **convergen en menos episodios** (+100 en la meta, ver abajo), así que puede entrenar menos y llegar a la misma ruta. Ajustar mis episodios a ~300–500 en el Difícil reduciría mi tiempo varias veces sin cambiar la ruta.

**Capturas del Visualizador — mi Q-Learning con el A\* de referencia como base:**

![TestBed — Fácil](capturas/testbed_facil.png)

*Fácil 8×8 (top-down): Q-Learning 14 pasos / 54 nodos / 0.03 s vs. A\* 14 / 49 / 0.00 s.*

![TestBed — Medio](capturas/testbed_medio.png)

*Medio 15×15 (isométrica): Q-Learning 28 pasos / 181 nodos / 0.12 s vs. A\* 28 / 139 / 0.00 s.*

![TestBed — Difícil](capturas/testbed_dificil.png)

*Difícil 25×25 (isométrica): Q-Learning 48 pasos / 430 nodos / 0.70 s vs. A\* 48 / 259 / 0.00 s.*

**Capturas del Visualizador — mi Q-Learning con el Q-Learning de referencia como base:**

![TestBed — Fácil vs. Q-Learning de referencia](capturas/testbed_qref_facil.png)

*Fácil 8×8 (top-down): mi Q-Learning 14 pasos / 54 nodos / 0.03 s vs. Q-Learning de referencia 14 / 54 / 0.03 s.*

![TestBed — Medio vs. Q-Learning de referencia](capturas/testbed_qref_medio.png)

*Medio 15×15 (isométrica): mi Q-Learning 28 pasos / 181 nodos / 0.12 s vs. Q-Learning de referencia 28 / 181 / 0.07 s.*

![TestBed — Difícil vs. Q-Learning de referencia](capturas/testbed_qref_dificil.png)

*Difícil 25×25 (isométrica): mi Q-Learning 48 pasos / 430 nodos / 0.70 s vs. Q-Learning de referencia 48 / 430 / 0.13 s.*

**¿Cómo influyen las recompensas del Q-Learning de referencia (−1 por paso, +100 en la meta, sin castigo por choque)?** Lo simulé con mi mismo código (fila "recompensas TestBed" de la tabla 5.5):

- **Converge en menos episodios** en el Medio y el Difícil (28 vs. 51 y 53 vs. 88). Con +100 y γ = 0.95 los valores cerca de la meta se vuelven **positivos** (+100 descontado por distancia), así que la "pendiente" hacia la meta es muy marcada y la ruta greedy apunta hacia ella en cuanto se propaga el premio. Con +10, a más de ~10 pasos de la meta todos los valores son negativos (≈ −1/(1−γ) = −20 en el límite) y en una zona poco explorada el 0 inicial de una acción no probada se ve "mejor" que el camino conocido, así que el agente tarda más en fijar la ruta.
- **Choca 7 a 9 veces más** (51 599 vs. 5 636 choques en el Medio). Si chocar cuesta lo mismo que dar un paso (−1), intentar entrar a una pared no se distingue mucho de moverse, y el agente no aprende a evitar paredes hasta que el +100 llega a esa celda. Con −10 aprende a evitar cada pared desde el primer choque.
- **La ruta final es la misma** (óptima) en ambos casos, porque las dos funciones de recompensa castigan cada paso: a la larga ambas prefieren la ruta más corta. Las diferencias están en el **costo del aprendizaje**, no en el resultado.
- **Esto coincide con lo que se ve en el TestBed:** mismos pasos y mismos nodos para los dos Q-Learning (las recompensas no cambian la ruta final ni las celdas que se terminan visitando), y diferencias solo en el costo del entrenamiento (tiempo). Ambos tardan mucho más que el A\* de referencia.

---

## 6. Reflexión

### ¿Planear (A\*) vs. aprender (Q-Learning)?

| | A\* (planear) | Q-Learning (aprender) |
|---|---|---|
| Qué necesita | El **mapa completo** y la meta antes de moverse | Solo poder actuar y recibir recompensas |
| Costo | Una sola búsqueda: 20–132 nodos, < 1 ms | Cientos o miles de episodios: visita todo el laberinto, miles de choques, 0.04–0.8 s |
| Resultado | Ruta óptima garantizada (heurística admisible) | Ruta óptima *si* entrena lo suficiente y con buenos hiperparámetros; si no, puede ciclarse |
| Variabilidad | Ninguna | Depende de la semilla (cuándo converge, choques) |
| Si cambia el mapa | Se vuelve a planear al instante | Hay que **reentrenar** (la tabla Q es para ese laberinto) |
| Ventaja propia | Eficiencia y garantías | No necesita modelo; funcionaría aunque las transiciones o recompensas fueran desconocidas o estocásticas, y después de entrenar **actuar es instantáneo** (solo leer la tabla) |

En resumen: **si se conoce el mapa, planear es muchísimo más barato**. Aprender vale la pena cuando no hay modelo del mundo, cuando el ambiente tiene incertidumbre, o cuando se va a reutilizar la política muchas veces y el costo de entrenar se amortiza.

### ¿Qué cambiaría para acelerar el aprendizaje?

- **Recompensas (*reward shaping*):** dar una pequeña recompensa por acercarse a la meta, p. ej. `F = γ·Φ(s') − Φ(s)` con `Φ(s) = −Manhattan(s, goal)` (*potential-based shaping*, que no cambia la política óptima). Sería meter la heurística de A\*, aunque requiere que el agente conozca la posición de la meta. Un premio más grande en la meta (+100, como el TestBed) también acelera la convergencia, pero conviene mantener el castigo a choques.
- **Inicialización optimista** (Q inicial alto) para forzar a probar cada acción una vez de forma sistemática.
- **Exploración:** decaer ε más rápido en ambientes deterministas (ya converge en < 100 episodios); o usar exploración dirigida (bonificación por celdas poco visitadas, UCB) en lugar de acciones totalmente aleatorias.
- **Propagar más rápido el premio:** Q(λ) / trazas de elegibilidad, o *experience replay* / Dyna-Q (repasar transiciones guardadas o un modelo aprendido para actualizar muchas veces la tabla por cada paso real).
- **Cortar episodios inútiles:** máximo de pasos más bajo cuando ε ya es pequeño.

### ¿Varios agentes aprendiendo con metas distintas?

- **Estado ampliado:** cada agente necesita saber, además de su celda, algo de los demás (al menos las celdas vecinas ocupadas), si no, el ambiente deja de ser Markoviano para él. La tabla Q crece mucho (`celdas × configuraciones de vecinos × acciones`), así que habría que usar estados locales o aproximación de funciones (redes neuronales, DQN).
- **Una tabla Q por agente** (aprendizaje independiente) o una tabla compartida condicionada a la meta (`Q(s, meta, a)`) si los agentes son iguales.
- **Recompensas:** castigo por chocar con otro agente (p. ej. −10 a ambos) y, si se quiere cooperación, una parte de recompensa común (todos ganan cuando todos llegan) para que no se estorben.
- **Ambiente no estacionario:** mientras los otros aprenden, el ambiente "cambia" para cada uno; convergencia más lenta, ε mayor por más tiempo o entrenamiento por turnos.
- **Acción "esperar"** (quedarse en la celda) para poder ceder el paso.

### ¿Cómo negociar el paso? Regla simple

**Regla de prioridad por distancia restante con espera:** antes de moverse, cada agente anuncia la celda a la que va. Si dos agentes quieren la misma celda o intercambiarse de celda:

1. Pasa el que tiene **más pasos restantes** hasta su meta (el que va más lejos); el otro **espera** un turno.
2. Si empatan, pasa el de **ID menor**.
3. Si un agente lleva **3 turnos esperando**, su prioridad sube al máximo (evita que alguien se quede bloqueado para siempre).

En Q-Learning esto puede aprenderse: el que cede recibe un costo de −1 (como un paso) y el choque un −10, así que aprenden que esperar es mejor que chocar.

### Hipótesis para el Desafío 4

| Variable | Mejor esperado | Por qué |
|---|---|---|
| **% de éxito (llega a la meta)** | **A\*** (100 % siempre que exista ruta), Q-Learning casi igual si entrena lo suficiente; robotito el peor | A\* es completo. Q-Learning llegó en 100 % de mis corridas, pero puede fallar con pocos episodios o laberintos más grandes. El robotito no tiene memoria ni conoce la meta; con límite de pasos fallará a menudo en laberintos densos. |
| **Pasos de la ruta / razón de optimalidad** | **A\* = Q-Learning** (1.0); robotito muy por encima | A\* es óptimo por la heurística admisible; Q-Learning convergió a la ruta óptima en todas las semillas. El robotito hace caminatas aleatorias (en el D1 llegó a 94 pasos para un trayecto de 4). |
| **Nodos explorados** | **A\*** | La heurística lo guía: 20–132 nodos contra todo el laberinto en BFS/Dijkstra y Q-Learning. El robotito visita pocas celdas distintas pero muchas veces. |
| **Tiempo de cómputo** | **A\***; robotito también barato por paso pero con muchos pasos; Q-Learning el más lento | A\* es una sola búsqueda. Q-Learning paga el entrenamiento completo. |
| **Choques** | **A\*** (0) | Conoce el mapa; Q-Learning choca miles de veces mientras aprende (0 en la ruta final); el robotito choca en cada obstáculo. |
| **Sensibilidad a densidad y distancia** | A\* la menos sensible; **Q-Learning** y robotito empeoran mucho | Más obstáculos y más distancia = más episodios para Q-Learning y más caminata para el robotito; para A\* solo son unos nodos más. |
| **Variabilidad entre corridas** | A\* (cero), luego Q-Learning (pequeña: ruta final igual, convergencia ±10–25 %), robotito (enorme) | A\* es determinista; el robotito es aleatorio en cada decisión. |
