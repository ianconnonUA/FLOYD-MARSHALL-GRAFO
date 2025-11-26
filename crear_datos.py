import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
import random
from math import radians, sin, cos, sqrt, asin

PESO_FACTOR_TIEMPO = 2
PESO_FACTOR_RIESGO = 4
RADIO_TIERRA_KM = 6371

DATOS_NODOS = {
    # ID: (Nombre, País, Lat, Lon, Riesgo Inicial)
    "A001": ("Base Principal Kinshasa", "DRC", -4.4419, 15.2663, 0), 
    "A002": ("Punto Conflictivo Goma", "DRC", -1.6792, 29.2239, 7),
    "A003": ("Punto Conflictivo Kalemie", "DRC", -5.9221, 29.1932, 6),
    "A004": ("Punto Conflictivo Beni", "DRC", 0.5000, 29.4700, 8), 
    "A005": ("Punto Conflictivo Bukavu", "DRC", -2.5036, 28.8687, 7),
    "A006": ("Punto Conflictivo Maiduguri", "Nigeria", 11.8384, 13.1408, 9), 
    "A007": ("Punto Conflictivo Kaduna", "Nigeria", 10.5186, 7.4217, 7),
    "A008": ("Punto Conflictivo Port Harcourt", "Nigeria", 4.8156, 7.0400, 5),
    "A009": ("Punto Conflictivo Abuja", "Nigeria", 9.0765, 7.3986, 4),
    "A010": ("Punto Conflictivo Douala", "Cameroon", 4.0511, 9.7679, 4),
    "A011": ("Punto Conflictivo Mogadishu", "Somalia", 2.0469, 45.3182, 8), 
    "A012": ("Punto Conflictivo Kismayo", "Somalia", -0.3700, 42.5470, 7),
    "A013": ("Punto Conflictivo Baidoa", "Somalia", 3.1000, 43.6400, 6),
    "A014": ("Punto Conflictivo Sana'a", "Yemen", 15.3694, 44.1910, 10), 
    "A015": ("Punto Conflictivo Khartoum", "Sudan", 15.5007, 32.5599, 5),
    "A016": ("Punto Conflictivo Omdurman", "Sudan", 15.6333, 32.4833, 6),
    "A017": ("Punto Conflictivo Juba", "South Sudan", 4.8517, 31.5825, 9), 
    "A018": ("Punto Conflictivo N'Djamena", "Chad", 12.1068, 15.0435, 6),
    "A019": ("Punto Conflictivo Mekele", "Ethiopia", 13.4967, 39.4764, 7),
    "A020": ("Punto Conflictivo Jima", "Ethiopia", 7.6667, 36.8333, 5),
    "A021": ("Punto Conflictivo Dire Dawa", "Ethiopia", 9.5936, 41.8661, 8), 
    "A022": ("Punto Conflictivo Yibuti", "Yibuti", 11.8315, 42.5938, 5),
    "A023": ("Punto Conflictivo Bangui", "CAR", 4.3947, 18.5582, 8), 
    "A024": ("Punto Conflictivo Luanda", "Angola", -8.8383, 13.2344, 5),
    "A025": ("Punto Conflictivo Maputo", "Mozambique", -25.9653, 32.5833, 4),
    "A026": ("Punto Conflictivo Harare", "Zimbabwe", -17.8252, 31.0335, 4),
    "A027": ("Punto Conflictivo Trípoli", "Libya", 32.8872, 13.5887, 7),
    "A028": ("Punto Conflictivo Gao", "Mali", 16.2732, 0.0450, 9), 
    "A029": ("Punto Conflictivo Niamey", "Niger", 13.5137, 2.1098, 6),
    "A030": ("Punto Conflictivo Mombasa", "Kenya", -4.0547, 39.6636, 6),
    "A031": ("Punto Conflictivo Kampala", "Uganda", 0.3476, 32.5825, 5)
}
TOTAL_NODOS = len(DATOS_NODOS)

def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calcula la distancia de Haversine entre dos puntos en kilómetros."""
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat / 2)**2 + cos(lat1) * cos(lat2) * sin(dlon / 2)**2
    c = 2 * asin(sqrt(a))
    return c * RADIO_TIERRA_KM

def calcular_metricas(p1_data: Dict, p2_data: Dict) -> Tuple[float, int, int, float]:
    """Calcula DISTANCIA_KM, TIEMPO_EST_HRS, RIESGO_SEGURIDAD y PESO_COMBINADO."""
    distancia = haversine(p1_data[2], p1_data[3], p2_data[2], p2_data[3])
    
    velocidad_media = random.uniform(30, 60)
    tiempo = int(distancia / velocidad_media + random.randint(1, 5)) 
    tiempo = max(2, tiempo)
    
    riesgo_base = max(p1_data[4], p2_data[4]) 
    
    # --- CONECTIVIDAD TOTAL: Sesgar riesgo bajo (Riesgo <= 5) ---
    if random.random() < 0.90: 
        riesgo = random.randint(1, 5) 
    else: 
        riesgo = random.randint(6, 10) 
        
    peso_combinado = (tiempo * PESO_FACTOR_TIEMPO) + (riesgo * PESO_FACTOR_RIESGO)
    
    return round(distancia, 2), tiempo, riesgo, round(peso_combinado, 2)


def generar_datos_geograficos() -> pd.DataFrame:
    """Define los 31 puntos geográficos."""
    puntos_geograficos = []
    
    for id_node, (nombre, pais, lat, lon, riesgo) in DATOS_NODOS.items():
        tipo = "BASE_PRINCIPAL" if id_node == "A001" else "PUNTO_CONFLICTIVO"
        descripcion = f"PUNTO_CONFLICTIVO: {pais}." if id_node != "A001" else "Base de Operaciones Principal."
        
        puntos_geograficos.append([id_node, nombre, tipo, pais, lat, lon, riesgo, descripcion])
        
    return pd.DataFrame(puntos_geograficos, 
                        columns=["ID", "NOMBRE", "TIPO", "PAIS", "LAT", "LON", "RIESGO_INICIAL", "DESCRIPCION"])

def generar_datos_rutas(df_puntos: pd.DataFrame) -> pd.DataFrame:
    """Genera 120 rutas unidireccionales con costos coherentes."""
    nodos = df_puntos['ID'].tolist()
    rutas_con_peso = []
    rutas_existentes = set()
    num_rutas_meta = 120 
    
    nodo_data_map = {row['ID']: (row['NOMBRE'], row['PAIS'], row['LAT'], row['LON'], row['RIESGO_INICIAL']) 
                     for index, row in df_puntos.iterrows()}

    # Rutas manuales críticas
    rutas_criticas_iniciales = [
        ("A001", "A002"), ("A001", "A007"), ("A001", "A024"), ("A001", "A010"),
        ("A005", "A002"), ("A008", "A007"), ("A015", "A017"), ("A030", "A011"),
        ("A024", "A001"), ("A031", "A001"), ("A016", "A001")
    ]
    
    for origen, destino in rutas_criticas_iniciales:
        if (origen, destino) in rutas_existentes: continue
        p1 = nodo_data_map[origen]
        p2 = nodo_data_map[destino]
        d, t, r, p = calcular_metricas(p1, p2)
        rutas_con_peso.append([origen, destino, d, t, r, p])
        rutas_existentes.add((origen, destino))


    # Generar el resto de rutas aleatorias (hasta 120)
    while len(rutas_con_peso) < num_rutas_meta:
        origen, destino = random.sample(nodos, 2)
        
        if (origen, destino) not in rutas_existentes and (destino, origen) not in rutas_existentes:
            p1 = nodo_data_map[origen]
            p2 = nodo_data_map[destino]
            d, t, r, p = calcular_metricas(p1, p2)
            
            if d > 4000 and p < 150: continue
                 
            rutas_con_peso.append([origen, destino, d, t, r, p])
            rutas_existentes.add((origen, destino))

    return pd.DataFrame(rutas_con_peso, 
                          columns=["ORIGEN", "DESTINO", "DISTANCIA_KM", "TIEMPO_EST_HRS", 
                                 "RIESGO_SEGURIDAD", "PESO_COMBINADO"])

def crear_base_datos_simulada_escalada():
    """Genera los archivos CSV de puntos y rutas."""
    
    df_puntos = generar_datos_geograficos()
    df_rutas = generar_datos_rutas(df_puntos)

    df_puntos.to_csv('puntos_geograficos.csv', index=False)
    df_rutas.to_csv('rutas_cruz_roja.csv', index=False)
    
    print("✅ Base de datos (Real 31 Nodos) creada exitosamente.")
    print(f"   - Total de nodos: {TOTAL_NODOS}")
    print(f"   - Total de rutas generadas: {len(df_rutas)}")
    
    return df_puntos, df_rutas

if __name__ == "__main__":
    crear_base_datos_simulada_escalada()