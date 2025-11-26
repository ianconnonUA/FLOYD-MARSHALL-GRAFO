import pandas as pd
from typing import Dict, List, Tuple
import numpy as np 

# EL FILTRO DE RIESGO MÁXIMO HA SIDO ELIMINADO PARA CONECTAR TODOS LOS NODOS.

class Graph:
    """
    Implementación de un grafo ponderado para Floyd-Warshall.
    """
    
    def __init__(self):
        self.nodes = set()
        self.edges = {}
        self.distances = {} 
        self.metrics = {} # Almacena distancia, tiempo, riesgo de la arista directa

    def add_node(self, value: str):
        """Añade un nodo al grafo"""
        self.nodes.add(value)
        self.edges[value] = []
    
    def add_edge(self, from_node: str, to_node: str, distance: float, time: int, risk: int, cost: float):
        """Añade una arista unidireccional con peso y almacena todas las métricas."""
        if from_node not in self.edges:
            self.add_node(from_node)
        if to_node not in self.edges:
            self.add_node(to_node)
            
        self.edges[from_node].append(to_node)
        self.distances[(from_node, to_node)] = cost 
        self.metrics[(from_node, to_node)] = {'distancia': distance, 'tiempo': time, 'riesgo': risk}
    
    def floyd_warshall(self) -> Tuple[np.ndarray, np.ndarray, Dict, List]:
        """
        Implementación de Floyd-Warshall para encontrar la ruta más corta (Costo) 
        y la matriz de predecesores (P).
        """
        nodes = sorted(list(self.nodes)) 
        n = len(nodes)
        node_index = {node: i for i, node in enumerate(nodes)}

        # Matriz de Distancias (D) y Predecesores (P)
        D = np.full((n, n), float('inf'))
        P = np.full((n, n), -1, dtype=int) 

        for i in range(n):
            D[i, i] = 0

        # Llenar distancias iniciales con PESO_COMBINADO
        for (u, v), cost in self.distances.items():
            i = node_index[u]
            j = node_index[v]
            D[i, j] = cost
            P[i, j] = i 

        # Algoritmo principal
        for k in range(n):
            for i in range(n):
                for j in range(n):
                    if D[i, k] != float('inf') and D[k, j] != float('inf'):
                        if D[i, k] + D[k, j] < D[i, j]:
                            D[i, j] = D[i, k] + D[k, j]
                            P[i, j] = P[k, j] 

        return D, P, node_index, nodes

def reconstruct_path(P: np.ndarray, nodes: List[str], node_index: Dict[str, int], start_node: str, end_node: str) -> List[str]:
    """
    Reconstruye el camino más corto entre dos nodos usando la matriz P.
    """
    start_idx = node_index[start_node]
    end_idx = node_index[end_node]
    
    if start_idx == end_idx:
        return [start_node]
    if P[start_idx, end_idx] == -1:
        return []

    path = []
    current_idx = end_idx
    while current_idx != start_idx and current_idx != -1:
        path.append(nodes[current_idx])
        current_idx = P[start_idx, current_idx]
    
    if current_idx == start_idx:
        path.append(start_node)
        path.reverse()
        return path
    else:
        return []

def construir_grafo_desde_csv(archivo_rutas: str, archivo_puntos: str) -> Graph:
    """
    Construye el grafo, incluyendo TODAS las rutas para asegurar conectividad.
    """
    df_rutas = pd.read_csv(archivo_rutas)
    df_puntos = pd.read_csv(archivo_puntos) 
    grafo = Graph()
    
    # Añadir todos los nodos
    for node_id in df_puntos['ID']:
        grafo.add_node(node_id)
    
    # Agregar TODAS las aristas (SIN FILTRO DE RIESGO)
    for _, fila in df_rutas.iterrows():
        grafo.add_edge(
            fila['ORIGEN'], 
            fila['DESTINO'], 
            fila['DISTANCIA_KM'],
            fila['TIEMPO_EST_HRS'],
            fila['RIESGO_SEGURIDAD'],
            fila['PESO_COMBINADO']
        )
    
    return grafo