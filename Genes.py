import itertools
import math
import random
import matplotlib.pyplot as plt
import numpy as np

# ==============================================================================
# 1. CONFIGURACIÓN INICIAL Y UBICACIONES DEL PROBLEMA
# ==============================================================================
SEMILLA_PRINCIPAL = 42

# Coordenadas (X, Y): Almacén A y destinos B, C, D, E
ubicaciones = {
    "A": (, ),  # Almacén (punto fijo de partida y regreso)
    "B": (, ),  # Destino 1
    "C": (, ),  # Destino 2
    "D": (, ),  # Destino 3
    "E": (, ),  # Destino 4
}

ALMACEN = "A"
DESTINOS = ["", "", "", ""]


# ==============================================================================
# 2. FUNCIONES DE DISTANCIA, REPRESENTACIÓN DE RUTA Y APTITUD (FITNESS)
# ==============================================================================
def calcular_distancia(punto1, punto2):
    """Calcula la distancia euclidiana entre dos ubicaciones."""
    x1, y1 = ubicaciones[punto1]
    x2, y2 = ubicaciones[punto2]
    return math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)


def crear_ruta():
    """Genera una ruta válida que parte de A, visita B, C, D, E y vuelve a A."""
    destinos_aleatorios = DESTINOS.copy()
    random.shuffle(destinos_aleatorios)
    return [ALMACEN] + destinos_aleatorios + [ALMACEN]


def calcular_distancia_total(ruta):
    """Calcula la distancia total de una ruta completa ['A', ..., 'A']."""
    distancia_total = 0.0
    for i in range(len(ruta) - 1):
        distancia_total += calcular_distancia(ruta[i], ruta[i + 1])
    return distancia_total


def calcular_fitness(ruta):
    """Calcula la aptitud (fitness): a menor distancia, mayor aptitud."""
    distancia = calcular_distancia_total(ruta)
    return 1.0 / (1.0 + distancia)


def crear_poblacion(tam_poblacion):
    """Crea una población inicial de rutas que parten de A."""
    return [crear_ruta() for _ in range(tam_poblacion)]


# ==============================================================================
# 3. OPERADORES GENÉTICOS (MANTENIENDO EL ALMACÉN 'A' FIJO AL INICIO Y AL FINAL)
# ==============================================================================
def seleccion_torneo(poblacion, k=3):
    """Selecciona k rutas al azar y devuelve una copia de la de mayor aptitud."""
    candidatos = random.sample(poblacion, k)
    ganadora = max(candidatos, key=calcular_fitness)
    return ganadora.copy()


def cruce_ox(padre1, padre2):
    """Cruce Ordenado (Order Crossover - OX).

    Opera sobre los destinos intermedios (índices 1 a -2) y mantiene el almacén
    'A' fijo como punto de partida y regreso.
    """
    p1_dest = padre1[1:-1]
    p2_dest = padre2[1:-1]
    n = len(p1_dest)
    i1, i2 = sorted(random.sample(range(n), 2))

    hijo_dest = [None] * n
    hijo_dest[i1 : i2 + 1] = p1_dest[i1 : i2 + 1]

    genes_pendientes = [gen for gen in p2_dest if gen not in hijo_dest]
    pos_pendiente = 0

    for i in range(n):
        if hijo_dest[i] is None:
            hijo_dest[i] = genes_pendientes[pos_pendiente]
            pos_pendiente += 1

    return [ALMACEN] + hijo_dest + [ALMACEN]


def mutacion_intercambio(ruta, prob_mutacion):
    """Intercambia dos destinos intermedios sin alterar el inicio ni el fin en A."""
    destinos_ruta = ruta[1:-1]
    if random.random() < prob_mutacion:
        idx1, idx2 = random.sample(range(len(destinos_ruta)), 2)
        destinos_ruta[idx1], destinos_ruta[idx2] = (
            destinos_ruta[idx2],
            destinos_ruta[idx1],
        )
    return [ALMACEN] + destinos_ruta + [ALMACEN]


# ==============================================================================
# 4. CICLO PRINCIPAL DEL ALGORITMO GENÉTICO CON ELITISMO
# ==============================================================================
def ejecutar_algoritmo_genetico(
    tam_poblacion=,
    generaciones=,
    prob_cruce=,
    prob_mutacion=,
    elitismo=,
    tam_torneo=,
    semilla=42,
    mostrar_progreso=True,
):
    """Ejecuta el proceso evolutivo completo y devuelve la mejor ruta e historial."""
    random.seed(semilla)
    np.random.seed(semilla)

    poblacion = crear_poblacion(tam_poblacion)
    historial_mejor_dist = []
    historial_promedio_dist = []

    mejor_ruta_global = min(poblacion, key=calcular_distancia_total).copy()
    mejor_dist_global = calcular_distancia_total(mejor_ruta_global)

    for gen in range(1, generaciones + 1):
        poblacion_ordenada = sorted(poblacion, key=calcular_distancia_total)

        mejor_gen = poblacion_ordenada[0]
        dist_gen = calcular_distancia_total(mejor_gen)
        prom_gen = np.mean([calcular_distancia_total(ind) for ind in poblacion])

        if dist_gen < mejor_dist_global:
            mejor_ruta_global = mejor_gen.copy()
            mejor_dist_global = dist_gen

        historial_mejor_dist.append(mejor_dist_global)
        historial_promedio_dist.append(prom_gen)

        if mostrar_progreso and (gen == 1 or gen % 10 == 0 or gen == generaciones):
            ruta_txt = " -> ".join(mejor_gen)
            print(
                f"Gen {gen:03d} | Mejor actual: {ruta_txt:<26} | "
                f"Dist: {dist_gen:.2f} | Mejor histórica: {mejor_dist_global:.2f}"
            )

        # 1. Elitismo: conservar las mejores rutas directamente
        nueva_poblacion = [ind.copy() for ind in poblacion_ordenada[:elitismo]]

        # 2. Reproducción: selección por torneo, cruce OX y mutación
        while len(nueva_poblacion) < tam_poblacion:
            padre1 = seleccion_torneo(poblacion, k=tam_torneo)
            padre2 = seleccion_torneo(poblacion, k=tam_torneo)

            if random.random() < prob_cruce:
                hijo1 = cruce_ox(padre1, padre2)
                hijo2 = cruce_ox(padre2, padre1)
            else:
                hijo1 = padre1.copy()
                hijo2 = padre2.copy()

            hijo1 = mutacion_intercambio(hijo1, prob_mutacion)
            hijo2 = mutacion_intercambio(hijo2, prob_mutacion)

            nueva_poblacion.append(hijo1)
            if len(nueva_poblacion) < tam_poblacion:
                nueva_poblacion.append(hijo2)

        poblacion = nueva_poblacion

    return (
        mejor_ruta_global,
        mejor_dist_global,
        historial_mejor_dist,
        historial_promedio_dist,
    )


# ==============================================================================
# 5. EVIDENCIA 1: COMPROBACIÓN INICIAL Y POBLACIÓN INICIAL (TAMAÑO = 6)
# ==============================================================================
print("=== COMPROBACIÓN DE EJEMPLOS DE LA GUÍA ===")
print(
    f"Distancia de prueba A -> B: {calcular_distancia('A', 'B'):.2f} "
    "(esperado: 6.32)"
)
ruta_ejemplo = ["A", "B", "D", "C", "E", "A"]
print(
    f"Ruta ejemplo {' -> '.join(ruta_ejemplo)} | "
    f"Dist: {calcular_distancia_total(ruta_ejemplo):.2f} | "
    f"Fitness: {calcular_fitness(ruta_ejemplo):.4f}\n"
)

random.seed(SEMILLA_PRINCIPAL)
poblacion_inicial = crear_poblacion(tam_poblacion=6)

print("=== POBLACIÓN INICIAL (TAMAÑO = 6, SEMILLA = 42) ===")
print(
    f"{'Ind.':<5} | {'Lista de ruta':<32} | {'Recorrido':<28} | "
    f"{'Dist.':<8} | {'Fitness':<8}"
)
print("-" * 92)
for idx, ruta in enumerate(poblacion_inicial, start=1):
    ruta_txt = " -> ".join(ruta)
    dist = calcular_distancia_total(ruta)
    fit = calcular_fitness(ruta)
    print(
        f"{idx:<5} | {str(ruta):<32} | {ruta_txt:<28} | "
        f"{dist:<8.2f} | {fit:<8.4f}"
    )
print()


# ==============================================================================
# 6. EVIDENCIA 2: EJECUCIÓN DEL ALGORITMO GENÉTICO (CONFIGURACIÓN BASE)
# ==============================================================================
print("=== EVOLUCIÓN DEL ALGORITMO GENÉTICO (CONFIGURACIÓN BASE) ===")
mejor_ruta, mejor_distancia, hist_mejor, hist_promedio = (
    ejecutar_algoritmo_genetico(
        tam_poblacion=6,
        generaciones=60,
        prob_cruce=0.90,
        prob_mutacion=0.15,
        elitismo=2,
        tam_torneo=3,
        semilla=SEMILLA_PRINCIPAL,
        mostrar_progreso=True,
    )
)

parte_y_regresa_a = (mejor_ruta[0] == ALMACEN) and (mejor_ruta[-1] == ALMACEN)
visita_unicos = (len(mejor_ruta[1:-1]) == len(DESTINOS)) and (
    set(mejor_ruta[1:-1]) == set(DESTINOS)
)
es_valida = parte_y_regresa_a and visita_unicos

print("\n=== RESULTADO FINAL Y VALIDACIÓN ===")
print("Mejor ruta (lista)               :", mejor_ruta)
print("Recorrido completo               :", " -> ".join(mejor_ruta))
print("Punto de partida                 :", mejor_ruta[0])
print("Punto de regreso                 :", mejor_ruta[-1])
print(f"Distancia total                  : {mejor_distancia:.2f}")
print(f"Aptitud (Fitness)                : {calcular_fitness(mejor_ruta):.4f}")
print(
    "¿Parte de A, visita B-E una vez y vuelve a A?:",
    "SÍ (Válida)" if es_valida else "NO (Inválida)",
)
print()


# ==============================================================================
# 7. EVIDENCIA 3: GRÁFICA DE EVOLUCIÓN DE LA DISTANCIA
# ==============================================================================
plt.figure(figsize=(9, 4.5))
generaciones_eje = range(1, len(hist_mejor) + 1)

plt.plot(
    generaciones_eje,
    hist_mejor,
    label="Mejor distancia histórica",
    color="#1f77b4",
    linewidth=2.5,
)
plt.plot(
    generaciones_eje,
    hist_promedio,
    label="Distancia promedio de la población",
    color="#ff7f0e",
    linestyle="--",
    linewidth=1.5,
)

plt.title("Evolución de la distancia a lo largo de las generaciones")
plt.xlabel("Generación")
plt.ylabel("Distancia total")
plt.grid(True, linestyle=":", alpha=0.7)
plt.legend()
plt.tight_layout()
plt.show()


# ==============================================================================
# 8. EVIDENCIA 4: GRÁFICA DE LA RUTA FINAL PARTIENDO DE A
# ==============================================================================
plt.figure(figsize=(6.8, 6.8))

for i in range(len(mejor_ruta) - 1):
    origen = mejor_ruta[i]
    destino = mejor_ruta[i + 1]
    x1, y1 = ubicaciones[origen]
    x2, y2 = ubicaciones[destino]
    dist_tramo = calcular_distancia(origen, destino)

    color_tramo = "#1f77b4" if i == 0 else "#2ca02c"
    plt.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="->", color=color_tramo, lw=2.2, shrinkA=9, shrinkB=9
        ),
    )
    xm, ym = (x1 + x2) / 2, (y1 + y2) / 2
    etiqueta_tramo = (
        f"Inicio ({dist_tramo:.2f})" if i == 0 else f"{dist_tramo:.2f}"
    )
    plt.text(
        xm,
        ym,
        etiqueta_tramo,
        fontsize=9,
        color="#0d47a1" if i == 0 else "#1b5e20",
        fontweight="bold" if i == 0 else "normal",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
    )

colores = {
    "A": "#1f77b4",
    "B": "#ff7f0e",
    "C": "#2ca02c",
    "D": "#d62728",
    "E": "#9467bd",
}
for nodo, (x, y) in ubicaciones.items():
    marcador = "s" if nodo == ALMACEN else "o"
    plt.scatter(
        x, y, s=240, color=colores[nodo], marker=marcador, edgecolors="black", zorder=5
    )
    etiqueta = f"{nodo} (Almacén: Inicio/Fin)" if nodo == ALMACEN else nodo
    plt.text(x + 0.25, y + 0.25, etiqueta, fontsize=10.5, fontweight="bold")

plt.title(
    f"Ruta final: {' -> '.join(mejor_ruta)}\nDistancia total: {mejor_distancia:.2f}"
)
plt.xlabel("Coordenada X")
plt.ylabel("Coordenada Y")
plt.xlim(-1, 9.8)
plt.ylim(-1, 9.5)
plt.grid(True, linestyle="-", alpha=0.3)
plt.tight_layout()
plt.show()


# ==============================================================================
# 9. EVIDENCIA 5: BÚSQUEDA EXHAUSTIVA Y TABLA DE EXPERIMENTOS (PARTE 3)
# ==============================================================================
todas_rutas = [[ALMACEN] + list(p) + [ALMACEN] for p in itertools.permutations(DESTINOS)]
optima_real = min(todas_rutas, key=calcular_distancia_total)
dist_optima_real = calcular_distancia_total(optima_real)

print("=== COMPROBACIÓN POR BÚSQUEDA EXHAUSTIVA (4! = 24 PERMUTACIONES) ===")
print("Ruta óptima global     :", " -> ".join(optima_real))
print(f"Distancia mínima exacta: {dist_optima_real:.2f}\n")

semillas_experimento = [42, 7, 13, 21, 34, 55, 89, 100, 2026, 999]
configuraciones = [
    {"exp": 1, "pop": 6, "gen": 60, "cruce": 0.90, "mut": 0.15},
    {"exp": 2, "pop": 10, "gen": 100, "cruce": 0.80, "mut": 0.10},
    {"exp": 3, "pop": 20, "gen": 200, "cruce": 0.90, "mut": 0.20},
]

print("=== TABLA COMPARATIVA DE EXPERIMENTOS (10 REPETICIONES POR CONFIGURACIÓN) ===")
print(
    f"{'Exp.':<5} | {'Pob.':<5} | {'Gen.':<5} | {'Cruce':<6} | {'Mut.':<6} | "
    f"{'Mejor dist.':<12} | {'Promedio':<10} | {'Peor dist.':<10}"
)
print("-" * 78)

for cfg in configuraciones:
    distancias_corridas = []
    for s in semillas_experimento:
        _, dist_final, _, _ = ejecutar_algoritmo_genetico(
            tam_poblacion=cfg["pop"],
            generaciones=cfg["gen"],
            prob_cruce=cfg["cruce"],
            prob_mutacion=cfg["mut"],
            elitismo=2,
            tam_torneo=3,
            semilla=s,
            mostrar_progreso=False,
        )
        distancias_corridas.append(dist_final)

    mejor_exp = min(distancias_corridas)
    prom_exp = np.mean(distancias_corridas)
    peor_exp = max(distancias_corridas)

    print(
        f"{cfg['exp']:<5} | {cfg['pop']:<5} | {cfg['gen']:<5} | "
        f"{cfg['cruce']*100:>4.0f}% | {cfg['mut']*100:>4.0f}% | "
        f"{mejor_exp:<12.2f} | {prom_exp:<10.2f} | {peor_exp:<10.2f}"
    )