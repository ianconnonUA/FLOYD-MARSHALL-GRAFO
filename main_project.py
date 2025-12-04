import pandas as pd
import numpy as np
import os
import webbrowser
from typing import List, Dict, Tuple
import folium
from folium.plugins import MarkerCluster, PolyLineTextPath  # <--- NUEVA IMPORTACIÓN
from tabulate import tabulate 

from algoritmo import Graph, construir_grafo_desde_csv, reconstruct_path 

# --------------------------------------------------------------------------------
# CONFIGURACIÓN
# --------------------------------------------------------------------------------
PUNTOS_FILE = 'puntos_geograficos.csv'
RUTAS_FILE = 'rutas_cruz_roja.csv'
HTML_FILE = 'circuito_cruz_roja_global.html'
ORIGEN_INICIAL = 'A001' # Base Principal

# --------------------------------------------------------------------------------
# HEURÍSTICA Y CÁLCULOS DE MÉTRICAS
# --------------------------------------------------------------------------------

def calculate_full_circuit_metrics(full_route: List[str], grafo: Graph) -> Dict:
    """Calcula la distancia, tiempo y riesgo total y promedio del circuito completo."""
    
    total_distancia = 0.0
    total_tiempo = 0.0
    total_riesgo = 0.0
    total_costo = 0.0
    num_segmentos = 0
    
    for i in range(len(full_route) - 1):
        origen = full_route[i]
        destino = full_route[i+1]
        
        metrics = grafo.metrics.get((origen, destino))
        cost = grafo.distances.get((origen, destino))
        
        if metrics and cost is not None:
            total_distancia += metrics['distancia']
            total_tiempo += metrics['tiempo']
            total_riesgo += metrics['riesgo']
            total_costo += cost
            num_segmentos += 1
        
    avg_riesgo = total_riesgo / num_segmentos if num_segmentos > 0 else 0
    
    return {
        'distancia': total_distancia,
        'tiempo': total_tiempo,
        'riesgo_total': total_riesgo,
        'costo_total': total_costo,
        'riesgo_promedio': avg_riesgo,
        'segmentos_contados': num_segmentos
    }

def nearest_neighbor_tsp_subset(D: np.ndarray, P: np.ndarray, nodes_all: List[str], node_index_all: Dict[str, int], mandatory_nodes: List[str], grafo: Graph) -> Dict:
    """
    Aplica la heurística del Vecino Más Cercano y reconstruye la ruta completa.
    """
    start_node = mandatory_nodes[0]
    nodes_to_visit = set(mandatory_nodes[1:])
    
    tsp_route = [start_node]
    full_path_nodes = [start_node]
    current_node = start_node
    
    # 1. Recorrido TSP (Selección de puntos críticos)
    while nodes_to_visit:
        current_index = node_index_all[current_node]
        min_cost = float('inf')
        next_node = None
        
        for candidate_node in nodes_to_visit:
            candidate_index = node_index_all[candidate_node]
            cost = D[current_index, candidate_index]
            
            if cost < min_cost:
                min_cost = cost
                next_node = candidate_node
        
        if next_node is None or min_cost == float('inf'):
            break 

        # Reconstruir el camino óptimo (de Floyd-Warshall) y agregarlo
        intermediate_path = reconstruct_path(P, nodes_all, node_index_all, current_node, next_node)
        
        full_path_nodes.extend(intermediate_path[1:]) 

        tsp_route.append(next_node)
        nodes_to_visit.remove(next_node)
        current_node = next_node

    # 2. Volver al nodo inicial (cerrar el circuito)
    final_return_cost = D[node_index_all[current_node], node_index_all[start_node]]
    
    circuito_completo = (final_return_cost != float('inf') and not nodes_to_visit)
    
    if circuito_completo:
        return_path = reconstruct_path(P, nodes_all, node_index_all, current_node, start_node)
        full_path_nodes.extend(return_path[1:])
        tsp_route.append(start_node)
        
    # 3. Calcular métricas detalladas del circuito completo
    metrics = calculate_full_circuit_metrics(full_path_nodes, grafo)
    
    return {
        'tsp_route': tsp_route,
        'full_route': full_path_nodes,
        'circuito_completo': circuito_completo,
        'nodos_pendientes': list(nodes_to_visit),
        'metrics': metrics
    }

# --------------------------------------------------------------------------------
# VISUALIZACIÓN (CON FLECHAS DE DIRECCIÓN)
# --------------------------------------------------------------------------------

def generar_visualizacion(df_puntos: pd.DataFrame, df_rutas_original: pd.DataFrame, resultado_tsp: Dict, nodos_imposibles: List[str], grafo: Graph):
    """
    Genera un mapa mundial interactivo usando Folium con flechas de dirección.
    """
    mapa = folium.Map(location=[5, 25], zoom_start=4, tiles="CartoDB positron")
    
    # 1. Rutas Originales (Gris) - TODAS
    for index, row in df_rutas_original.iterrows():
        origen_data = df_puntos[df_puntos['ID'] == row['ORIGEN']].iloc[0]
        destino_data = df_puntos[df_puntos['ID'] == row['DESTINO']].iloc[0]
        
        puntos = [[origen_data['LAT'], origen_data['LON']], 
                  [destino_data['LAT'], destino_data['LON']]]
        
        color = 'darkgrey'
        tooltip_text = f"Costo: {row['PESO_COMBINADO']:.2f} | Riesgo: {row['RIESGO_SEGURIDAD']}"
        
        folium.PolyLine(
            puntos, 
            color=color, 
            weight=1.5, 
            opacity=0.3, # Un poco más transparente para resaltar la ruta óptima
            tooltip=tooltip_text
        ).add_to(mapa)

    # 2. Ruta Óptima (Naranja) - CON FLECHAS DE DIRECCIÓN
    if resultado_tsp['circuito_completo']:
        full_route = resultado_tsp['full_route']
        for i in range(len(full_route) - 1):
            origen_id = full_route[i]
            destino_id = full_route[i+1]
            
            if (origen_id, destino_id) in grafo.metrics:
                origen_data = df_puntos[df_puntos['ID'] == origen_id].iloc[0]
                destino_data = df_puntos[df_puntos['ID'] == destino_id].iloc[0]
                
                metrics = grafo.metrics[(origen_id, destino_id)]
                cost = grafo.distances[(origen_id, destino_id)]
                
                tooltip_text = f"Tramo Óptimo: {origen_id} -> {destino_id}<br>"
                tooltip_text += f"Costo: {cost:.2f} | Tiempo: {metrics['tiempo']}h | Riesgo: {metrics['riesgo']}"
                
                # Crear la línea del tramo
                linea_tramo = folium.PolyLine(
                    [[origen_data['LAT'], origen_data['LON']], 
                     [destino_data['LAT'], destino_data['LON']]],
                    color='orange', 
                    weight=5.0, # Línea más gruesa para destacar
                    opacity=0.9,
                    tooltip=tooltip_text
                ).add_to(mapa)

                # --- AGREGAR FLECHAS DE DIRECCIÓN ---
                # Usamos PolyLineTextPath para dibujar flechas sobre la línea
                PolyLineTextPath(
                    linea_tramo,
                    '      ►      ',  # El símbolo de flecha con espacios para repetición
                    repeat=True,
                    offset=8,        # Desplazamiento para centrar sobre la línea
                    attributes={'fill': 'black', 'font-weight': 'bold', 'font-size': '20'}
                ).add_to(mapa)

    # 3. Nodos (Puntos Conflictivos y Base)
    marker_cluster = MarkerCluster().add_to(mapa)
    
    for index, row in df_puntos.iterrows():
        lat, lon = row['LAT'], row['LON']
        
        if row['ID'] == ORIGEN_INICIAL:
            icon = folium.Icon(color='blue', icon='home', prefix='fa')
            popup_html = f"<b>{row['ID']} - {row['NOMBRE']}</b><br>TIPO: BASE CENTRAL"
        else:
            color = 'darkred' if row['RIESGO_INICIAL'] > 7 else 'orange'
            icon = folium.Icon(color=color, icon='fa-crosshairs', prefix='fa')
            popup_html = f"<b>{row['ID']} - {row['NOMBRE']}</b><br>País: {row['PAIS']}<br>RIESGO Inicial: {row['RIESGO_INICIAL']}"
            
        folium.Marker(
            [lat, lon],
            icon=icon,
            tooltip=row['NOMBRE'],
            popup=popup_html
        ).add_to(marker_cluster)

    mapa.save(HTML_FILE)
    webbrowser.open(f'file://{os.path.abspath(HTML_FILE)}')
    print(f"✅ Visualización guardada en '{HTML_FILE}' y abierta en el navegador.")


def ejecutar_optimizacion_circuito():
    """
    Función que ejecuta el proceso de optimización completo.
    """
    print(f"--- 🚚 Optimizador de Circuito Logístico Global (Conectividad Total) ---")
    
    if not os.path.exists(RUTAS_FILE) or not os.path.exists(PUNTOS_FILE):
        print(f"ERROR: No se encontraron los archivos de datos. Ejecute 'crear_datos.py' primero.")
        return

    df_puntos = pd.read_csv(PUNTOS_FILE)
    df_rutas_original = pd.read_csv(RUTAS_FILE)
    
    # 1. Construir el Grafo (TODAS las rutas)
    grafo = construir_grafo_desde_csv(RUTAS_FILE, PUNTOS_FILE)
    print(f"Grafo construido: {len(grafo.nodes)} nodos totales.")

    # 2. Calcular Rutas Mínimas (Floyd-Warshall)
    print("Calculando la matriz de costos mínimos (APSP) y predecesores...")
    D, P, node_index, nodes_all = grafo.floyd_warshall()

    # 3. Identificar Nodos Obligatorios (TODOS, sin filtro)
    nodos_obligatorios = df_puntos[df_puntos['TIPO'] == 'PUNTO_CONFLICTIVO']['ID'].tolist()
    
    nodos_alcanzables_tsp = [ORIGEN_INICIAL] + nodos_obligatorios
    
    print(f"Nodos totales en el circuito: {len(nodos_alcanzables_tsp)}")
    
    # 4. Aplicar Heurística para encontrar el circuito (TSP)
    print(f"Aplicando la heurística del Vecino Más Cercano sobre los {len(nodos_alcanzables_tsp)} puntos...")
    resultado_tsp = nearest_neighbor_tsp_subset(D, P, nodes_all, node_index, nodos_alcanzables_tsp, grafo)

    # 5. Mostrar Resultados
    print("\n==================================================================================")
    print("✅ RESULTADO DEL CIRCUITO ÓPTIMO (HEURÍSTICO) - Floyd-Warshall")
    print("==================================================================================")
    
    if resultado_tsp['circuito_completo']:
        metrics = resultado_tsp['metrics']
        
        print("✅ CIRCUITO ENCONTRADO Y CERRADO")
        print(f"Nodos Críticos Visitados: {len(nodos_alcanzables_tsp)} de {len(nodos_alcanzables_tsp)} totales.")
        print("----------------------------------------------------------------------------------")
        
        # Tabla de métricas
        datos_tabla = [
            ["Costo Total Optimizado", f"{metrics['costo_total']:.2f} (P. Combinado)"],
            ["Tiempo Estimado Total", f"{metrics['tiempo']:.2f} horas"],
            ["Distancia Total Recorrida", f"{metrics['distancia']:.2f} km"],
            ["Riesgo Promedio del Circuito", f"{metrics['riesgo_promedio']:.2f}"]
        ]
        print(tabulate(datos_tabla, headers=["MÉTRICA", "VALOR"], tablefmt="pipe"))
        print("----------------------------------------------------------------------------------")
        
        print("SECUENCIA DE PUNTOS CRÍTICOS:")
        print(" -> ".join(resultado_tsp['tsp_route']))
        print("\nCAMINO COMPLETO (Incluye Nodos Intermedios):")
        print(" -> ".join(resultado_tsp['full_route']))
    else:
        print("❌ ADVERTENCIA: No se pudo completar el circuito.")
        print(f"Último nodo alcanzado: {resultado_tsp['full_route'][-1]}")
        print(f"Nodos faltantes: {len(resultado_tsp['nodos_pendientes'])}")

    # 6. Generar Visualización
    generar_visualizacion(df_puntos, df_rutas_original, resultado_tsp, [], grafo)

if __name__ == "__main__":
    ejecutar_optimizacion_circuito()