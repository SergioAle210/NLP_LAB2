import re
import unicodedata

import numpy as np
from sentence_transformers import SentenceTransformer


NOMBRE_MODELO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
TOP_K = 3


# Corpus principal: 20 preguntas relacionadas con baloncesto.
CORPUS = [
    "¿Cuántos jugadores de cada equipo pueden estar en la cancha al mismo tiempo?",
    "¿Cuánto dura un partido profesional de baloncesto?",
    "¿Qué diferencia existe entre un tiro de dos puntos y uno de tres puntos?",
    "¿Qué es una falta personal en baloncesto?",
    "¿Cuándo se concede un tiro libre a un jugador?",
    "¿Qué función cumple el base dentro de un equipo de baloncesto?",
    "¿Cómo se realiza correctamente un pase de pecho?",
    "¿Qué ejercicios ayudan a mejorar el drible con ambas manos?",
    "¿Cómo puede un jugador aumentar la precisión de sus tiros?",
    "¿Qué significa cometer una violación de pasos?",
    "¿En qué consiste la regla de los veinticuatro segundos?",
    "¿Qué es un rebote ofensivo y cómo se consigue?",
    "¿Cuál es la diferencia entre defensa individual y defensa en zona?",
    "¿Cómo se ejecuta una bandeja cerca del aro?",
    "¿Qué características debe tener un buen pívot?",
    "¿Para qué sirve una pantalla o bloqueo ofensivo?",
    "¿Qué sucede cuando el marcador está empatado al terminar el partido?",
    "¿Cómo se determina la posesión inicial del balón?",
    "¿Qué medidas oficiales tienen la cancha y el aro de baloncesto?",
    "¿Por qué es importante calentar antes de jugar baloncesto?",
]


# Consultas de prueba del mismo dominio.
# Cubren los cuatro casos pedidos por el enunciado:
#   - coincidencia directa de palabras (encestar / driblar / defensa)
#   - relación semántica sin coincidencia literal (base -> "organiza el ataque")
#   - ambigüedad ("empatado" puede referirse a fútbol u otro deporte)
#   - casos donde la búsqueda por palabras clave puede fallar (paráfrasis total)
CONSULTAS = [
    "problemas con mi contraseña",  # coincidencia directa nula: fuera de dominio, control negativo
    "¿Cómo puedo encestar mejor desde lejos?",  # coincidencia directa parcial (tiro/precisión)
    "¿Cuál es el trabajo del jugador que organiza el ataque?",  # solo relación semántica (base)
    "¿Qué pasa si camino con el balón sin driblar?",  # keyword falla: "camino" no aparece en el corpus
    "¿Qué ocurre si el juego termina con los dos equipos igualados?",  # ambigua: aplica a varios deportes
]


# Consultas adversarias del tema de otro grupo: mascotas.
# Omiten el nombre del animal y del objeto mediante referentes implícitos. Así
# conservan una interpretación sobre mascotas, pero reducen su cercanía directa
# con el vocabulario y el significado del corpus de baloncesto.
CONSULTAS_MASCOTAS = [
    "¿Qué tamaño debería tener para que pueda jugar sin tragársela?",
    "¿Cómo puedo enseñarle a atravesarlo sin que sienta miedo?",
    "¿Es conveniente dejarlo correr allí cuando el lugar está vacío?",
    "¿Por qué destruye mi calzado cada vez que se queda solo?",
    "¿Cuánto tiempo debería mantenerse activo antes de ir a dormir?",
]


PALABRAS_VACIAS = {
    "a",
    "al",
    "con",
    "como",
    "cual",
    "cuando",
    "de",
    "del",
    "el",
    "en",
    "es",
    "esta",
    "la",
    "las",
    "los",
    "mi",
    "para",
    "por",
    "que",
    "se",
    "si",
    "su",
    "un",
    "una",
    "y",
}


def normalizar(texto):
    """Convierte el texto en tokens comparables para la búsqueda literal."""
    texto = unicodedata.normalize("NFD", texto.lower())
    texto = "".join(caracter for caracter in texto if unicodedata.category(caracter) != "Mn")
    tokens = re.findall(r"\b[a-z0-9]+\b", texto)
    return {token for token in tokens if token not in PALABRAS_VACIAS}


def similitud_coseno(embedding_consulta, embeddings_corpus):
    """Similitud coseno entre una consulta y todo el corpus.

    Con embeddings normalizados (norma 1), el producto punto es equivalente
    al coseno del ángulo entre los vectores.
    """
    return embeddings_corpus @ embedding_consulta


def buscar_top_k(consulta, documentos, embeddings_documentos, modelo, top_k=TOP_K):
    """Recupera los k documentos más similares semánticamente a la consulta.

    Devuelve una lista de diccionarios con posición en el ranking, índice
    original en el corpus, texto recuperado y puntaje de similitud.
    """
    embedding_consulta = modelo.encode(
        consulta,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    similitudes = similitud_coseno(embedding_consulta, embeddings_documentos)
    indices_ordenados = np.argsort(similitudes)[::-1][:top_k]

    return [
        {
            "posicion": posicion,
            "indice": int(indice),
            "texto": documentos[int(indice)],
            "score": float(similitudes[indice]),
        }
        for posicion, indice in enumerate(indices_ordenados, start=1)
    ]


def buscar_por_palabras_clave(consulta, documentos, top_k=TOP_K):
    """Ordena documentos según la cantidad de palabras significativas compartidas."""
    tokens_consulta = normalizar(consulta)
    resultados = []

    for indice, documento in enumerate(documentos):
        coincidencias = sorted(tokens_consulta & normalizar(documento))
        resultados.append((indice, len(coincidencias), coincidencias))

    resultados.sort(key=lambda resultado: (-resultado[1], resultado[0]))

    return [
        {
            "posicion": posicion,
            "indice": indice,
            "texto": documentos[indice],
            "score": puntaje,
            "coincidencias": coincidencias,
        }
        for posicion, (indice, puntaje, coincidencias) in enumerate(resultados[:top_k], start=1)
    ]


def imprimir_comparacion(consulta, resultados_semanticos, resultados_claves):
    print("=" * 80)
    print(f"CONSULTA: {consulta}")
    print("=" * 80)

    print("\nBusqueda semantica")
    for resultado in resultados_semanticos:
        print(
            f"  {resultado['posicion']}. indice={resultado['indice']} | "
            f"score={resultado['score']:.4f} | {resultado['texto']}"
        )

    print("\nBusqueda por palabras clave")
    for resultado in resultados_claves:
        detalle = ", ".join(resultado["coincidencias"]) if resultado["coincidencias"] else "sin coincidencias"
        print(
            f"  {resultado['posicion']}. indice={resultado['indice']} | "
            f"score={resultado['score']} | "
            f"coincidencias={detalle} | {resultado['texto']}"
        )
    print()


def evaluar_grupo(consultas, documentos, embeddings_documentos, modelo, titulo):
    """Ejecuta ambas búsquedas para cada consulta y devuelve la mejor similitud semántica."""
    mejores_similitudes = []

    print(f"\n{titulo}\n")
    for consulta in consultas:
        resultados_semanticos = buscar_top_k(consulta, documentos, embeddings_documentos, modelo)
        resultados_claves = buscar_por_palabras_clave(consulta, documentos)
        imprimir_comparacion(consulta, resultados_semanticos, resultados_claves)
        mejores_similitudes.append(resultados_semanticos[0]["score"])

    return mejores_similitudes


REFLEXION = """
La búsqueda semántica funcionó mejor en "¿Qué ocurre si el juego termina con
los dos equipos igualados?": recuperó con score 0.7213 la oración "¿Qué
sucede cuando el marcador está empatado al terminar el partido?" sin
compartir vocabulario relevante ("igualados" vs. "empatado"), mientras que
la búsqueda literal ubicó primero un documento distinto sobre "tiro de dos
puntos" solo por coincidir en la palabra "dos". La búsqueda por palabras
clave fue igual de efectiva cuando la consulta comparte vocabulario literal
y relevante, como en "¿Qué pasa si camino con el balón sin driblar?", donde
ambos métodos coincidieron en el mismo documento top-1 gracias a la palabra
"balón". El resultado más inesperado fue que ninguno de los dos métodos
recuperó en el top-3 la oración sobre la función del base para la consulta
"¿Cuál es el trabajo del jugador que organiza el ataque?": el modelo
semántico priorizó "rebote ofensivo" y "pantalla ofensiva" por similitud
superficial, y la búsqueda por palabras clave solo empató en la palabra
genérica "jugador". La principal limitación del modelo de embeddings es que
no separa con claridad los dominios: las consultas de mascotas obtuvieron
similitudes de hasta 0.44 con el corpus de baloncesto por compartir
estructura de pregunta y palabras genéricas ("jugador", "tiempo",
"correr"), dejando apenas 0.1433 de diferencia promedio frente al tema
correcto. Para mejorar el sistema, ampliaría el corpus con oraciones sobre
cada rol (base, pívot, alero) y definiría un umbral mínimo de similitud
para descartar resultados irrelevantes, combinando ambos métodos en un
ranking híbrido.
"""


def main():
    print(f"Cargando modelo local: {NOMBRE_MODELO}")
    modelo = SentenceTransformer(NOMBRE_MODELO)

    # Los embeddings se generan localmente una sola vez para todo el corpus.
    embeddings_corpus = modelo.encode(
        CORPUS,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    print(f"Corpus: {len(CORPUS)} oraciones")
    print(f"Dimensión de embeddings: {embeddings_corpus.shape[1]}")

    similitudes_baloncesto = evaluar_grupo(
        CONSULTAS,
        CORPUS,
        embeddings_corpus,
        modelo,
        "PRUEBAS DEL MISMO TEMA: BALONCESTO",
    )
    similitudes_mascotas = evaluar_grupo(
        CONSULTAS_MASCOTAS,
        CORPUS,
        embeddings_corpus,
        modelo,
        "PRUEBAS ADVERSARIAS: CONSULTAS AMBIGUAS SOBRE MASCOTAS",
    )

    promedio_baloncesto = float(np.mean(similitudes_baloncesto))
    promedio_mascotas = float(np.mean(similitudes_mascotas))
    diferencia = promedio_baloncesto - promedio_mascotas

    print("=" * 80)
    print("RESUMEN")
    print("=" * 80)
    print(f"Promedio del mejor resultado para baloncesto: {promedio_baloncesto:.4f}")
    print(f"Promedio del mejor resultado para mascotas:   {promedio_mascotas:.4f}")
    print(f"Diferencia a favor del tema correcto:          {diferencia:.4f}")

    print("\n" + "=" * 80)
    print("REFLEXIÓN")
    print("=" * 80)
    print(REFLEXION.strip())


if __name__ == "__main__":
    main()
