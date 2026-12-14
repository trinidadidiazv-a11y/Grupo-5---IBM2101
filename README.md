# Grupo-5---IBM2101

# Detección de Neumonía Pediátrica con CNNs y su Diferenciación Viral

## IBM2101 – Imágenes Biomédicas

**Pontificia Universidad Católica de Chile**  
Instituto de Ingeniería Biológica y Médica  
Segundo semestre de 2026

### Integrantes – Grupo 5

- Fernanda Bley
- Mauricio Cabrera
- Trinidad Díaz
- Rocío Navas Nervi

---

## 1. Descripción del proyecto

El presente proyecto tiene como objetivo evaluar la capacidad de una red neuronal convolucional (CNN) para detectar neumonía en radiografías pediátricas de tórax y analizar su comportamiento frente a otras patologías respiratorias con hallazgos radiográficos similares, como la bronquitis y la bronquiolitis.

Para ello, se utilizó una arquitectura ResNet50 preentrenada sobre ImageNet, adaptada mediante aprendizaje por transferencia (Transfer Learning) y ajuste fino (Fine-tuning) para realizar una clasificación binaria entre neumonía y ausencia de hallazgos.

El modelo fue entrenado utilizando un subconjunto de la base de datos pediátrica VinDr-PCXR. Posteriormente, se evaluó su desempeño mediante una matriz de confusión y métricas de clasificación. Adicionalmente, se analizó su capacidad de diferenciación frente a otras patologías respiratorias y se utilizó el método Grad-CAM para visualizar las regiones de las radiografías que contribuyeron positivamente a sus predicciones.

### Objetivos

- Entrenar y evaluar un clasificador binario de neumonía en radiografías pediátricas.
- Evaluar el comportamiento del modelo frente a imágenes de bronquitis y bronquiolitis.
- Analizar mediante Grad-CAM las regiones de las imágenes que contribuyen a las predicciones del modelo.

### Ejecutar en Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/trinidadidiazv-a11y/Grupo-5---IBM2101/blob/main/main.ipynb)

---

## 2. Cómo ejecutar

### 2.1. Entorno de ejecución

El proyecto fue desarrollado en Python utilizando Google Colab y las bibliotecas TensorFlow y Keras.

Se recomienda utilizar un entorno con GPU para acelerar el entrenamiento y la evaluación del modelo.

| Requerimiento | Especificación |
|---|---|
| Lenguaje | Python 3 |
| Entorno | Google Colab |
| Acelerador recomendado | GPU NVIDIA T4 |
| Framework de aprendizaje profundo | TensorFlow / Keras |
| Formato de imágenes | DICOM |
| Formato del modelo entrenado | Keras (.keras) |

### 2.2. Instrucciones de ejecución

1. Abrir el notebook `main.ipynb` mediante el botón Open in Colab.
2. Seleccionar Entorno de ejecución → Cambiar tipo de entorno de ejecución.
3. Seleccionar GPU como acelerador de hardware.
4. Mantener la variable `ENTRENAR = False` para utilizar el modelo previamente entrenado.
5. Seleccionar Entorno de ejecución → Ejecutar todas.

La ejecución contempla la instalación de las dependencias, la obtención de los datos y del modelo entrenado, el preprocesamiento de las imágenes, la evaluación del clasificador y la generación de los resultados experimentales.

### 2.3. Modos de ejecución

| Variable | Función |
|---|---|
| `ENTRENAR = False` | Carga el modelo previamente entrenado y ejecuta los experimentos de evaluación. |
| `ENTRENAR = True` | Construye y entrena el modelo mediante Transfer Learning y Fine-tuning antes de ejecutar los experimentos. |

El modo de ejecución predeterminado corresponde a `ENTRENAR = False`, con el objetivo de reducir el tiempo y los recursos computacionales necesarios para reproducir los resultados.

### 2.4. Tiempos de ejecución

| Procedimiento | Tiempo aproximado |
|---|---:|
| Descarga de datos y modelo | Depende de la conexión |
| Primera fase de entrenamiento: Transfer Learning | 6 min 30 s |
| Segunda fase de entrenamiento: Fine-tuning | 24 min |
| Entrenamiento completo | 30 min 30 s |
| Predicción sobre el conjunto de clasificación binaria | 1 min 32 s |
| Predicción sobre bronquitis y bronquiolitis | 1 min 7 s |
| Generación de mapas Grad-CAM | [COMPLETAR] |
| Ejecución completa sin entrenamiento | [COMPLETAR] |

Los tiempos pueden variar dependiendo del hardware asignado por Google Colab, la disponibilidad de recursos y la velocidad de descarga de los archivos.

---

## 3. Estructura del repositorio

La estructura prevista para la entrega final es la siguiente:

```text
REPOSITORIO/
│
├── main.ipynb
│   Notebook principal que contiene la implementación,
│   el entrenamiento y los experimentos del proyecto.
│
├── README.md
│   Descripción del proyecto e instrucciones de ejecución.
│
├── requirements.txt
│   Dependencias y versiones de las bibliotecas utilizadas.
│
├── results/
│   Figuras y tablas generadas mediante main.ipynb.
│   │
│   ├── figura_2a_matriz_confusion.png
│   ├── figura_2b_ejemplos_clasificacion.png
│   ├── figura_3_gradcam_bronquitis.png
│   ├── figura_4_gradcam_bronquiolitis.png
│   ├── tabla_2_metricas.csv
│   └── tabla_3_patologias_similares.csv
│
└── tests/
    Verificaciones del funcionamiento de la implementación.
```

Los datos de gran tamaño y el modelo entrenado no se almacenan directamente en el repositorio.

Los pesos del modelo se distribuyen mediante los archivos asociados al release `entrega-final`.

La obtención de las radiografías debe realizarse mediante un mecanismo autorizado que respete las condiciones de acceso y distribución de VinDr-PCXR.

---

## 4. Datos

### 4.1. Fuente de los datos

Para el desarrollo del proyecto se utilizó un subconjunto de la base de datos VinDr-PCXR (Vietnamese Pediatric Chest X-ray), disponible a través de PhysioNet.

Esta base de datos corresponde a una colección de radiografías pediátricas de tórax en formato DICOM, acompañadas de etiquetas asociadas a diferentes hallazgos y patologías respiratorias.

La base de datos original contiene 9.125 estudios, distribuidos de la siguiente manera:

| Conjunto | Número de estudios |
|---|---:|
| Entrenamiento | 7.728 |
| Prueba | 1.397 |
| Total | 9.125 |

Fuente oficial:

https://physionet.org/content/vindr-pcxr/1.0.0/

### 4.2. Subconjunto utilizado

Para este proyecto se trabajó con un subconjunto de los datos originales, manteniendo la separación entre los conjuntos de entrenamiento y prueba.

Durante la indexación de los archivos, el notebook registró las siguientes cantidades antes de aplicar los filtros de selección:

| Conjunto | Archivos encontrados |
|---|---:|
| Entrenamiento | 1.570 |
| Prueba | 398 |
| Total | 1.968 |

Para el entrenamiento del clasificador se seleccionaron las radiografías etiquetadas como neumonía o ausencia de hallazgos.

Las radiografías de bronquitis y bronquiolitis sin etiqueta de neumonía fueron utilizadas posteriormente para evaluar el comportamiento del modelo frente a patologías respiratorias similares.

| Categoría | Entrenamiento | Evaluación |
|---|---:|---:|
| Sin hallazgos (No finding) | [COMPLETAR] | 132 |
| Neumonía (Pneumonia) | [COMPLETAR] | 89 |
| Bronquitis (Bronchitis) | No utilizada como clase de entrenamiento | 83 |
| Bronquiolitis (Bronchiolitis) | No utilizada como clase de entrenamiento | 75 |

El tamaño del archivo comprimido correspondiente al subconjunto utilizado es de [COMPLETAR] MB.

### 4.3. Obtención de los datos

La versión de desarrollo del notebook utiliza la herramienta `gdown` para descargar un archivo comprimido que contiene el subconjunto de VinDr-PCXR desde Google Drive.

Posteriormente, el archivo se descomprime en el entorno de Google Colab, donde se indexan las radiografías y se procesan los archivos CSV que contienen sus etiquetas.

La estructura de los datos utilizada por el notebook es:

```text
vindr-pcxr/
│
├── train/
│   Radiografías DICOM de entrenamiento.
│
├── test/
│   Radiografías DICOM de prueba.
│
├── image_labels_train.csv
│   Etiquetas de entrenamiento.
│
└── image_labels_test.csv
    Etiquetas de prueba.
```

La disponibilidad de los datos para reproducir los experimentos está sujeta a las condiciones de acceso de PhysioNet. El mecanismo de descarga de la entrega final debe contar con la autorización correspondiente.

### 4.4. Preprocesamiento

Antes de introducir las radiografías en la red neuronal, se aplicaron las siguientes transformaciones:

1. Lectura de los archivos DICOM.
2. Inversión de la escala de grises en imágenes con interpretación fotométrica MONOCHROME1.
3. Normalización de intensidades entre 0 y 255.
4. Redimensionamiento a 224 × 224 píxeles.
5. Replicación de la imagen en tres canales.
6. Aplicación del preprocesamiento específico de ResNet50.

Durante el entrenamiento se incorporaron, además, técnicas de aumento de datos mediante rotaciones, traslaciones y variaciones de escala.

### 4.5. Licencia

La base de datos VinDr-PCXR se encuentra bajo la licencia:

**PhysioNet Restricted Health Data License 1.5.0**

El acceso a los datos está restringido a usuarios registrados que acepten el acuerdo de uso correspondiente.

Licencia:

https://physionet.org/content/vindr-pcxr/view-license/1.0.0/

Las radiografías no se incluyen directamente en este repositorio y no deben redistribuirse sin la autorización correspondiente.

### 4.6. Referencias del conjunto de datos

Pham, H. H., Tran, T. T., & Nguyen, H. Q. (2022). VinDr-PCXR: An open, large-scale pediatric chest X-ray dataset for interpretation of common thoracic diseases (version 1.0.0). PhysioNet.

https://doi.org/10.13026/k8qc-na36

Pham, H. H., Nguyen, N. H., Tran, T. T., Nguyen, T. N. M., & Nguyen, H. Q. (2023). PediCXR: An open, large-scale chest radiograph dataset for interpretation of common thoracic diseases in children. Scientific Data, 10, 240.

https://doi.org/10.1038/s41597-023-02102-5

---

## 5. Implementación propia y paquetes utilizados

### 5.1. Implementación realizada por el equipo

El equipo desarrolló la adaptación de la arquitectura ResNet50 al problema de clasificación binaria, el procesamiento de las radiografías, el procedimiento de entrenamiento, la evaluación de las predicciones y la implementación de Grad-CAM.

| Función o módulo | Descripción |
|---|---|
| `preparar_dataframe()` | Selección de las imágenes y etiquetas correspondientes a las clases de interés. |
| `read_img()` | Lectura, corrección de la escala de grises y normalización de imágenes DICOM para su visualización. |
| `cargar_dicom_resnet()` | Preprocesamiento de las imágenes para obtener una entrada compatible con ResNet50. |
| `tf_parse()` | Integración del preprocesamiento de imágenes en el flujo de datos de TensorFlow. |
| Pipeline de datos | Organización de las imágenes en lotes para el entrenamiento y la evaluación. |
| Arquitectura del clasificador | Adaptación de ResNet50 mediante Global Average Pooling, Dropout y una capa densa con activación sigmoide. |
| Transfer Learning | Entrenamiento del clasificador manteniendo congeladas las capas de ResNet50. |
| Fine-tuning | Ajuste de las últimas 30 capas de ResNet50 y del clasificador. |
| Evaluación binaria | Obtención de predicciones, aplicación del umbral de clasificación y construcción de la matriz de confusión. |
| Evaluación de patologías similares | Selección y evaluación de imágenes de bronquitis y bronquiolitis sin etiqueta de neumonía. |
| `tf_parse_img()` | Preparación de imágenes sin etiquetas para realizar predicciones sobre patologías similares. |
| `preparar_para_gradcam()` | Estandarización de las imágenes para la generación de mapas Grad-CAM. |
| `generar_gradcam()` | Cálculo de los gradientes y mapas de activación que contribuyen positivamente a la predicción. |
| Visualización de resultados | Generación de gráficos, ejemplos de clasificación y mapas de calor. |

### 5.2. Bibliotecas disponibles públicamente

| Biblioteca | Función en el proyecto |
|---|---|
| TensorFlow | Entrenamiento, procesamiento de datos, cálculo de gradientes y evaluación de la red neuronal. |
| Keras | Construcción y configuración de la arquitectura del modelo. |
| NumPy | Operaciones numéricas y matriciales. |
| Pandas | Lectura, filtrado y procesamiento de etiquetas y resultados. |
| Pydicom | Lectura de imágenes en formato DICOM. |
| Pylibjpeg | Decodificación de imágenes DICOM comprimidas. |
| Pylibjpeg-libjpeg | Soporte adicional para la decodificación de imágenes DICOM. |
| OpenCV | Redimensionamiento de imágenes y mapas de activación. |
| Scikit-learn | Cálculo de la matriz de confusión y ponderación de clases. |
| Matplotlib | Visualización de radiografías, gráficos y mapas de calor. |
| Gdown | Descarga de archivos desde Google Drive en la versión de desarrollo. |
| OS y Glob | Administración, búsqueda e indexación de archivos. |
| Random | Selección aleatoria de ejemplos para visualización. |

### 5.3. Métodos y recursos provenientes de terceros

#### ResNet50

Se utilizó la arquitectura ResNet50 disponible en Keras, junto con sus pesos preentrenados sobre ImageNet.

El equipo conservó la estructura convolucional de la red y sustituyó su clasificador original por uno adaptado a la detección de neumonía.

Referencia:

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. IEEE Conference on Computer Vision and Pattern Recognition.

https://doi.org/10.1109/CVPR.2016.90

Documentación:

https://keras.io/api/applications/resnet/

#### Ponderación de clases

La configuración de los pesos de las clases se basó en el procedimiento descrito en el siguiente tutorial:

https://www.geeksforgeeks.org/machine-learning/how-does-the-classweight-parameter-in-scikit-learn-work/

El procedimiento se adaptó a las dos clases del proyecto, utilizando las etiquetas del conjunto de entrenamiento y la función `compute_class_weight()` de Scikit-learn para calcular los pesos correspondientes.

#### Grad-CAM

La implementación de Grad-CAM se basa en el método propuesto por Selvaraju et al. El procedimiento se adaptó a la arquitectura del clasificador binario utilizado en este proyecto, considerando la salida sigmoide y los mapas de características de la última etapa convolucional de ResNet50.

Referencia:

Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2020). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. International Journal of Computer Vision, 128(2), 336–359.

https://doi.org/10.1007/s11263-019-01228-7

---

## 6. Correspondencia con el informe

El notebook contiene los procedimientos experimentales utilizados para obtener los resultados presentados en el informe.

### 6.1. Organización de los experimentos

| Sección del notebook | Contenido |
|---|---|
| Configuración | Instalación e importación de dependencias. |
| Obtención de datos | Descarga, lectura e indexación de las radiografías. |
| Preprocesamiento | Transformación de las imágenes DICOM. |
| Arquitectura y entrenamiento | Construcción del modelo, Transfer Learning y Fine-tuning. |
| Experimento 1 | Evaluación de la clasificación binaria. |
| Experimento 2 | Evaluación de bronquitis y bronquiolitis. |
| Experimento 3 | Generación de mapas Grad-CAM. |

### 6.2. Figuras y tablas del informe

La siguiente tabla establece la correspondencia entre los elementos del informe, las celdas del notebook de desarrollo que contienen los procedimientos asociados y los archivos previstos para guardar los resultados de la entrega final.

La numeración de las celdas comienza en cero.

| Elemento del informe | Sección del notebook | Celdas originales | Archivo de salida previsto |
|---|---|---|---|
| Figura 1. Cadena de procesamiento | Diagrama conceptual | No aplica | Elaboración externa al notebook |
| Figura 2.a. Matriz de confusión | Experimento 1 | 17–20 | `results/figura_2a_matriz_confusion.png` |
| Figura 2.b. Ejemplos de clasificación | Experimento 1 | 21 | `results/figura_2b_ejemplos_clasificacion.png` |
| Figura 3. Grad-CAM de bronquitis | Experimento 3 | 32–35 | `results/figura_3_gradcam_bronquitis.png` |
| Figura 4. Grad-CAM de bronquiolitis | Experimento 3 | 32–35 | `results/figura_4_gradcam_bronquiolitis.png` |
| Tabla 1. Bibliotecas utilizadas | Implementación | 0–1 | Tabla descriptiva del informe |
| Tabla 2. Métricas de evaluación | Experimento 1 | 17–20, cálculo a partir de la matriz de confusión | `results/tabla_2_metricas.csv` |
| Tabla 3. Patologías similares | Experimento 2 | 25–28 | `results/tabla_3_patologias_similares.csv` |

La Figura 3 corresponde al caso de bronquitis con mayor puntuación de neumonía. La Figura 4 corresponde al tercer caso de bronquiolitis dentro de la selección ordenada según dicha puntuación.

### 6.3. Resultados principales

#### Experimento 1: Clasificación binaria

El modelo fue evaluado sobre un conjunto de prueba de 221 radiografías.

| Métrica | Resultado |
|---|---:|
| Exactitud | 73,30 % |
| Sensibilidad | 64,04 % |
| Especificidad | 79,55 % |
| Precisión | 67,86 % |

La matriz de confusión obtenida fue:

| Etiqueta real / Predicción | Sin hallazgos | Neumonía |
|---|---:|---:|
| Sin hallazgos | 105 | 27 |
| Neumonía | 32 | 57 |

#### Experimento 2: Evaluación de patologías similares

Se evaluaron 158 radiografías etiquetadas como bronquitis o bronquiolitis, excluyendo aquellas con etiqueta de neumonía.

| Parámetro | Bronquitis | Bronquiolitis |
|---|---:|---:|
| Número de imágenes | 83 | 75 |
| Puntuación media de neumonía | 41,16 % | 46,75 % |
| Mediana | 36,26 % | 49,62 % |
| Puntuación máxima | 94,46 % | 89,75 % |

#### Experimento 3: Análisis de explicabilidad

Se generaron mapas Grad-CAM para las diez radiografías de bronquitis y las diez de bronquiolitis con mayores puntuaciones de neumonía.

Los mapas permitieron observar activaciones tanto en regiones pulmonares como extrapulmonares, proporcionando información para analizar las limitaciones del clasificador.

---

## 7. Modelos entrenados

### 7.1. Arquitectura

El modelo implementado utiliza ResNet50 como extractor de características visuales y un clasificador binario adaptado a la detección de neumonía.

La arquitectura se compone de:

1. Entrada de dimensiones 224 × 224 × 3.
2. Aumento de datos durante el entrenamiento.
3. ResNet50 preentrenada sobre ImageNet.
4. Global Average Pooling.
5. Dropout con tasa de 0,5.
6. Capa densa con una única neurona.
7. Función de activación sigmoide.

La salida corresponde a una puntuación entre 0 y 1 asociada a la presencia de neumonía.

Se utiliza un umbral de clasificación de 0,5.

### 7.2. Disponibilidad del modelo

El modelo entrenado se encuentra almacenado en formato Keras (.keras), incluyendo su arquitectura y los parámetros aprendidos durante el entrenamiento.

| Parámetro | Descripción |
|---|---|
| Nombre del modelo | ResNet50-G5.keras |
| Formato | Keras |
| Tamaño aproximado | 211 MB |
| Versión de Keras registrada en el modelo | 3.13.2 |
| Arquitectura base | ResNet50 |
| Pesos iniciales | ImageNet |
| Tarea | Clasificación binaria |
| Ubicación prevista | Release entrega-final |

Enlace previsto de descarga:

https://github.com/USUARIO/REPOSITORIO/releases/download/entrega-final/ResNet50-G5.keras

### 7.3. Entrenamiento

El entrenamiento del modelo se organizó en dos etapas.

#### Fase 1: Transfer Learning

Se mantuvieron congeladas las capas de ResNet50, aprovechando los pesos previamente aprendidos sobre ImageNet y entrenando únicamente el nuevo clasificador.

#### Fase 2: Fine-tuning

Se descongelaron las últimas 30 capas de ResNet50 para permitir que la extracción de características se adaptara al contexto de las radiografías pulmonares.

Durante esta etapa se redujo la tasa de aprendizaje para realizar ajustes graduales sobre los parámetros previamente aprendidos.

### 7.4. Hiperparámetros

| Hiperparámetro | Transfer Learning | Fine-tuning |
|---|---:|---:|
| Épocas programadas | 5 | 15 |
| Tamaño de lote | 32 | 32 |
| Tasa de aprendizaje | 0,0001 | 0,00001 |
| Optimizador | Adam | Adam |
| Función de pérdida | Binary Cross-Entropy | Binary Cross-Entropy |
| Capas entrenables de ResNet50 | Ninguna | Últimas 30 |
| Dropout | 0,5 | 0,5 |
| Regularización L2 | 0,0001 | 0,0001 |
| Ponderación de clases | Sí | Sí |

La configuración del aumento de datos corresponde a:

| Transformación | Magnitud |
|---|---:|
| Rotación aleatoria | ±7,2° |
| Traslación horizontal | ±5 % |
| Traslación vertical | ±5 % |
| Zoom aleatorio | Factor 0,05 |

### 7.5. Hardware y tiempo de entrenamiento

El notebook fue configurado para ejecutarse en Google Colab con una GPU NVIDIA T4.

El hardware efectivamente utilizado para obtener los pesos entregados corresponde a [COMPLETAR].

Según los tiempos registrados en los comentarios del notebook:

| Etapa | Tiempo aproximado |
|---|---:|
| Transfer Learning | 6 min 30 s |
| Fine-tuning | 24 min |
| Total | 30 min 30 s |

### 7.6. Reentrenamiento del modelo

Para entrenar nuevamente el modelo, se debe abrir el notebook en Google Colab, seleccionar un entorno con GPU y configurar:

```python
ENTRENAR = True
```

Posteriormente, se deben ejecutar todas las celdas del notebook en orden.

Para reproducir los resultados del informe sin repetir el entrenamiento, se debe utilizar:

```python
ENTRENAR = False
```

El historial de entrenamiento deberá estar disponible junto con los pesos entrenados en el release `entrega-final`, permitiendo consultar la evolución de las métricas y de la función de pérdida sin repetir el entrenamiento.

---

## Consideraciones finales

Este proyecto fue desarrollado con fines académicos en el contexto del curso IBM2101 – Imágenes Biomédicas.

El modelo presenta limitaciones relacionadas con la sensibilidad, la diferenciación entre patologías respiratorias similares, la resolución espacial de las imágenes y la capacidad de generalización frente a otros conjuntos de datos.

Por lo tanto, los resultados deben interpretarse dentro del contexto experimental del proyecto y no constituyen una herramienta validada para el diagnóstico clínico.

## ENLACE A GOOGLE COLAB:
https://colab.research.google.com/drive/1cpk7_snTTjjoFlICwPeOjgAvMBqGYSi8
