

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
consultas incluyen palabras que también aparecen en baloncesto, como
“pelota”, “aro”, “cancha” y “entrenar”, para intentar confundir la búsqueda
por palabras clave. La comparación cualitativa evalúa si los embeddings
capturan que el significado de esas consultas pertenece a otro tema y les
asignan una similitud menor con el corpus de baloncesto.

## Ejecución

```bash
pip install -r requirements.txt
python lab2.py
```
