## Preguntas de análisis

# 1. ¿Qué es una secuencia en el contexto de redes neuronales recurrentes?
Una secuencia es un conjunto de datos ordenados que se procesan en un orden específico, como palabras en una frase.
# 2. ¿Qué diferencia existe entre una RNN simple y una LSTM?
Una RNN simple tiene dificultades con dependencias largas, mientras que una LSTM puede recordar información por más tiempo.
# 3. ¿Qué función cumple el encoder?
El encoder convierte la frase de entrada en una representación numérica resumida.
# 4. ¿Qué función cumple el decoder?
El decoder genera la traducción a partir de esa representación.
# 5. ¿Por qué se usan los tokens `<start>` y `<end>`?
Se usan para indicar el inicio y fin de la traducción.
# 6. ¿Por qué el modelo funciona mejor con frases que ya vio durante el entrenamiento?
Porque ya aprendió esos patrones durante el entrenamiento.
# 7. ¿Qué dificultades presenta traducir del ruso al español?
El orden de las palabras y las diferencias gramaticales entre ambos idiomas.
# 8. ¿Por qué este enfoque fue importante antes de la aparición de Transformers?
Porque permitió trabajar con texto secuencial antes de los Transformers.
# 9. ¿Por qué este modelo no puede competir con Google Translate o DeepL?
Porque tiene pocos datos y no generaliza bien como modelos grandes.
# 10. ¿Qué necesitaría mejorar para acercarse a un traductor real?
Se necesitaría más datos, mejor arquitectura y uso de Transformers.

## CONCLUSIÓN:
En este laboratorio comprendí el funcionamiento de un modelo Seq2Seq basado en LSTM para traducción de texto. Aprendí cómo se procesan las secuencias mediante tokenización, padding y el uso de encoder-decoder. También entendí la importancia de los tokens especiales para guiar la generación de texto. Sin embargo, observé que el modelo tiene limitaciones al trabajar con pocos datos, ya que no generaliza bien con frases nuevas. Esto demuestra la necesidad de más datos y modelos más avanzados para obtener mejores resultados en traducción automática.