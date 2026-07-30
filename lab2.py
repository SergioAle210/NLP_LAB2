import re
import unicodedata

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


NOMBRE_MODELO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
TOP_K = 3


# Corpus principal: 20 preguntas relacionadas con baloncesto.
PREGUNTAS_BALONCESTO = [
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


# Consultas del mismo dominio utilizadas para probar la recuperación.
CONSULTAS_BALONCESTO = [
    "¿Cómo puedo encestar mejor desde lejos?",
    "¿Cuál es el trabajo del jugador que organiza el ataque?",
    "¿Qué pasa si camino con el balón sin driblar?",
    "¿Cómo funciona la defensa por zonas?",
    "¿Qué ocurre si el juego termina con los dos equipos igualados?",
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


def busqueda_palabras_clave(consulta, documentos, top_k=TOP_K):
    """Ordena documentos según la cantidad de palabras significativas compartidas."""
    tokens_consulta = normalizar(consulta)
    resultados = []

    for indice, documento in enumerate(documentos):
        coincidencias = tokens_consulta & normalizar(documento)
        resultados.append((indice, len(coincidencias), sorted(coincidencias)))

    resultados.sort(key=lambda resultado: (-resultado[1], resultado[0]))
    return resultados[:top_k]


def busqueda_embeddings(consulta, documentos, embeddings_documentos, modelo, top_k=TOP_K):
    """Devuelve los documentos con mayor similitud coseno respecto a la consulta."""
    embedding_consulta = modelo.encode(
        [consulta],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    similitudes = cosine_similarity(embedding_consulta, embeddings_documentos)[0]
    indices = np.argsort(similitudes)[::-1][:top_k]
    return [(int(indice), float(similitudes[indice])) for indice in indices]


def imprimir_resultados(consulta, documentos, resultados_embeddings, resultados_claves):
    print(f"\nConsulta: {consulta}")
    print("  Top-k con embeddings:")
    for posicion, (indice, similitud) in enumerate(resultados_embeddings, start=1):
        print(f"    {posicion}. {similitud:.4f} | {documentos[indice]}")

    print("  Top-k con palabras clave:")
    for posicion, (indice, puntaje, coincidencias) in enumerate(resultados_claves, start=1):
        detalle = ", ".join(coincidencias) if coincidencias else "sin coincidencias"
        print(f"    {posicion}. {puntaje} coincidencia(s) [{detalle}] | {documentos[indice]}")


def evaluar_grupo(consultas, documentos, embeddings_documentos, modelo, titulo):
    """Ejecuta ambas búsquedas y devuelve la mejor similitud de cada consulta."""
    print(f"\n{'=' * 80}\n{titulo}\n{'=' * 80}")
    mejores_similitudes = []

    for consulta in consultas:
        resultados_embeddings = busqueda_embeddings(
            consulta,
            documentos,
            embeddings_documentos,
            modelo,
        )
        resultados_claves = busqueda_palabras_clave(consulta, documentos)
        imprimir_resultados(
            consulta,
            documentos,
            resultados_embeddings,
            resultados_claves,
        )
        mejores_similitudes.append(resultados_embeddings[0][1])

    return mejores_similitudes


def main():
    print(f"Cargando modelo local: {NOMBRE_MODELO}")
    modelo = SentenceTransformer(NOMBRE_MODELO)

    # Los embeddings se generan localmente una sola vez para todo el corpus.
    embeddings_baloncesto = modelo.encode(
        PREGUNTAS_BALONCESTO,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    print(
        f"Embeddings generados: {embeddings_baloncesto.shape[0]} preguntas, "
        f"{embeddings_baloncesto.shape[1]} dimensiones."
    )

    similitudes_baloncesto = evaluar_grupo(
        CONSULTAS_BALONCESTO,
        PREGUNTAS_BALONCESTO,
        embeddings_baloncesto,
        modelo,
        "PRUEBAS DEL MISMO TEMA: BALONCESTO",
    )
    similitudes_mascotas = evaluar_grupo(
        CONSULTAS_MASCOTAS,
        PREGUNTAS_BALONCESTO,
        embeddings_baloncesto,
        modelo,
        "PRUEBAS ADVERSARIAS: CONSULTAS AMBIGUAS SOBRE MASCOTAS",
    )

    promedio_baloncesto = float(np.mean(similitudes_baloncesto))
    promedio_mascotas = float(np.mean(similitudes_mascotas))
    diferencia = promedio_baloncesto - promedio_mascotas

    print(f"Promedio del mejor resultado para baloncesto: {promedio_baloncesto:.4f}")
    print(f"Promedio del mejor resultado para mascotas:   {promedio_mascotas:.4f}")
    print(f"Diferencia a favor del tema correcto:          {diferencia:.4f}")
    print(
        "\nLas consultas de baloncesto deberían recuperar preguntas por su significado, "
        "aunque no repitan exactamente las mismas palabras. Las consultas de mascotas "
        "son deliberadamente ambiguas: omiten el animal o el objeto mediante pronombres "
        "y descripciones indirectas. Por eso la búsqueda por palabras clave encuentra "
        "pocas coincidencias y los embeddings deberían asignarles, en promedio, una "
        "similitud menor con el corpus de baloncesto."
    )


if __name__ == "__main__":
    main()
