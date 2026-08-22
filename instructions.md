

El programa debe incluir
- Mínimo de 20 oraciones en español.
- Mínimo 5 consultas de prueba.
- Generación de embeddings locales.
- Ranking top-k por similitud coseno. 
- Una búsqueda simple por palabras clave.
- Comparación cualitativa.

## Tema seleccionado

El corpus principal contiene 20 preguntas en español relacionadas con
baloncesto.

## Comparación con otro grupo

Se utilizan cinco consultas adversarias relacionadas con mascotas. Estas
consultas omiten el animal o el objeto mediante referentes implícitos e
incluyen términos genéricos como “jugar”, “tiempo” y “correr”. La comparación
cualitativa evalúa si los embeddings capturan que el significado pertenece a
otro tema y le asignan una similitud menor con el corpus de baloncesto.

## Ejecución

Con `uv` (recomendado, el proyecto ya está configurado con `pyproject.toml` y
`uv.lock`):

```bash
uv sync
uv run lab2.py
```

`uv sync` crea/actualiza `.venv/` con exactamente las versiones fijadas en
`uv.lock`; `uv run` ejecuta el script dentro de ese entorno sin necesidad de
activarlo manualmente.

Alternativa sin `uv`:

```bash
pip install -r requirements.txt
python lab2.py
```

La primera ejecución descarga el modelo
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (~470 MB) desde
Hugging Face y lo cachea localmente.

## Entrega

`lab2.py` contiene la implementación completa (corpus, consultas, embeddings,
similitud coseno, top-k, búsqueda por palabras clave, comparación con el
formato pedido y la reflexión de 150-250 palabras).
