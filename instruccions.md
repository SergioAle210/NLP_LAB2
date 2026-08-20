## 1. Descripción
 

En este laboratorio construirá un motor de búsqueda semántica simple utilizando embeddings locales de Hugging Face.
 

El sistema deberá recibir una consulta del usuario, convertirla en un vector, compararla contra un corpus de oraciones previamente indexado y devolver los resultados más relevantes según similitud coseno.
 

Además, comparará este enfoque contra una búsqueda básica por palabras clave para analizar ventajas y limitaciones de ambos métodos.
 

---
 

## 2. Objetivos De Aprendizaje
 

Al finalizar el laboratorio, el estudiante podrá:
 

- Explicar qué es un embedding de oración.
- Generar embeddings usando un modelo local de `sentence-transformers`.
- Calcular similitud coseno entre una consulta y un corpus.
- Implementar recuperación top-k.
- Comparar búsqueda semántica contra búsqueda por palabras clave.
- Analizar errores y resultados inesperados de un sistema de recuperación.
 

---
 

## 3. Contexto
 

La búsqueda tradicional por palabras clave puede fallar cuando la consulta y el documento usan palabras distintas para expresar una idea similar.
 

Ejemplo:
 

```text
Consulta: problemas con mi contraseña
Documento relevante: No puedo iniciar sesión en mi cuenta.
```
 

Aunque el documento no contiene la palabra `contraseña`, semánticamente puede ser relevante.
 

Los embeddings permiten representar texto como vectores y comparar significado mediante métricas como similitud coseno.
 

---
 

## 4. Dependencias
 

Debe instalar las siguientes librerías:
 

```bash
pip install sentence-transformers numpy scikit-learn
```
 

Si trabaja en Google Colab:
 

```python
!pip install sentence-transformers numpy scikit-learn
```
 

Modelo recomendado:
 

```text
sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
```
 

Este modelo funciona razonablemente bien en español y puede ejecutarse en CPU.
 

---
 

## 5. Archivos
 

Se proporciona un archivo guía:
 

```text
laboratorio_2_busqueda_semantica_guia.py
```
 

Debe trabajar sobre una copia de ese archivo.
 

Nombre sugerido para la entrega:
 

```text
laboratorio_2_apellido_nombre.py
```
 

---
 

## 6. Pipeline Esperado
 

Su programa debe implementar el siguiente flujo:
 

```text
Corpus de oraciones
  -> generación de embeddings
  -> consulta del usuario
  -> embedding de la consulta
  -> similitud coseno
  -> ranking top-k
  -> comparación con keyword search
```
 

---
 

## 7. Parte A: Corpus
 

Debe construir un corpus de al menos **20 oraciones en español**.
 

El corpus debe pertenecer a un dominio coherente, por ejemplo:
 

- Soporte técnico.
- Biblioteca universitaria.
- Comercio electrónico.
- Servicios bancarios.
- Salud.
- Trámites universitarios.
 

Ejemplo:
 

```python
CORPUS = [
    "No puedo iniciar sesión en mi cuenta.",
    "Olvidé mi clave de acceso al sistema.",
    "El usuario desea cambiar su contraseña.",
]
```
 

---
 

## 8. Parte B: Consultas
 

Debe definir al menos **5 consultas de prueba**.
 

Las consultas deben incluir casos donde:
 

- Hay coincidencia directa de palabras.
- No hay coincidencia directa, pero sí relación semántica.
- La consulta es ambigua.
- La búsqueda por palabras clave pueda fallar.
 

Ejemplo:
 

```python
CONSULTAS = [
    "problemas con mi contraseña",
    "no puedo entrar a mi cuenta",
    "quiero cambiar mi email",
]
```
 

---
 

## 9. Parte C: Generación De Embeddings
 

Debe cargar el modelo recomendado y generar embeddings para el corpus.
 

Ejemplo:
 

```python
from sentence_transformers import SentenceTransformer
 

modelo = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
embeddings = modelo.encode(CORPUS, normalize_embeddings=True)
```
 

Debe imprimir:
 

- Número de oraciones en el corpus.
- Dimensión de los embeddings.
 

Ejemplo:
 

```text
Corpus: 24 oraciones
Dimensión de embeddings: 384
```
 

---
 

## 10. Parte D: Similitud Coseno
 

Debe implementar una función para calcular similitud coseno entre la consulta y el corpus.
 

Si usa embeddings normalizados, puede usar producto punto:
 

```python
def similitud_coseno(embedding_consulta, embeddings_corpus):
    return embeddings_corpus @ embedding_consulta
```
 

También puede usar `cosine_similarity` de `scikit-learn` si lo prefiere.
 

---
 

## 11. Parte E: Recuperación Top-k
 

Debe implementar una función que devuelva los `k` documentos más relevantes.
 

Cada resultado debe incluir:
 

- Posición en el ranking.
- Índice original en el corpus.
- Texto recuperado.
- Puntaje de similitud.
 

Ejemplo de salida:
 

```text
Consulta: problemas con mi contraseña
 

Busqueda semantica
  1. score=0.7812 | Olvidé mi clave de acceso al sistema.
  2. score=0.7345 | No puedo iniciar sesión en mi cuenta.
  3. score=0.6901 | El sistema recomienda restablecer la clave.
```
 

---
 

## 12. Parte F: Búsqueda Por Palabras Clave
 

Debe implementar una búsqueda simple por palabras clave.
 

La función debe:
 

- Tokenizar la consulta.
- Tokenizar cada oración del corpus.
- Contar palabras compartidas.
- Ordenar resultados por número de coincidencias.
 

Ejemplo conceptual:
 

```python
def buscar_por_palabras_clave(consulta, corpus, top_k=3):
    tokens_consulta = tokenizar_simple(consulta)
    # comparar contra cada documento
```
 

Esta búsqueda será usada como línea base para comparar contra la búsqueda semántica.
 

---
 

## 13. Parte G: Comparación De Resultados
 

Para cada consulta, debe imprimir:
 

- Resultados de búsqueda semántica.
- Resultados de búsqueda por palabras clave.
 

Ejemplo:
 

```text
================================================================================
CONSULTA: no puedo entrar a mi cuenta
================================================================================
 

Busqueda semantica
  1. score=0.8123 | No puedo iniciar sesión en mi cuenta.
  2. score=0.7451 | Necesito recuperar el acceso porque perdí mis credenciales.
  3. score=0.7022 | La cuenta fue bloqueada por demasiados intentos fallidos.
 

Busqueda por palabras clave
  1. score=2 | coincidencias=mi, cuenta | No puedo iniciar sesión en mi cuenta.
  2. score=1 | coincidencias=cuenta | La cuenta fue bloqueada por demasiados intentos fallidos.
  3. score=0 | coincidencias=sin coincidencias | Olvidé mi clave de acceso al sistema.
```
 

---
 

## 14. Reflexión Requerida
 

Incluya una reflexión de **150 a 250 palabras** respondiendo:
 

- ¿En qué consulta funcionó mejor la búsqueda semántica?
- ¿En qué consulta funcionó mejor la búsqueda por palabras clave?
- ¿Qué resultado fue inesperado?
- ¿Qué limitaciones observó en el modelo de embeddings?
- ¿Cómo mejoraría el corpus o el método de recuperación?