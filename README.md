# Práctica 2 · Autoencoders (AA2)

Eliminación de ruido y superresolución sobre **MNIST** con autoencoders, partiendo del código visto en clase.

**Entrega:** domingo 6 de diciembre de 2026.

## Estructura

| Notebook | Contenido | Nivel | Responsable |
|---|---|---|---|
| `01_ruido_basico.ipynb` | Ruido gaussiano (σ = 0.5). Se entrenan el autoencoder **denso** y el **convolucional** de clase, se comparan por MSE en test y se elige el mejor | Básico | Amado (CPU) |
| `02_ruido_niveles.ipynb` | El convolucional entrenado con σ = 0.1, 0.3, 0.5, 0.7 y 1.0: tabla y gráfica de MSE según σ | Avanzado | Daniel (GPU) |
| `03_superres_basico.ipynb` | Superresolución 14×14 → 28×28 y 7×7 → 28×28 (convolucional y denso) | Básico | Amado (CPU) |
| `04_superres_otras.ipynb` | Otras resoluciones de entrada (4, 10, 21 → 28) y de salida (7 → 14, 14 → 56) | Avanzado | Daniel (GPU) |

Cada notebook es independiente: lleva sus imports, la carga de MNIST, el modelo, el entrenamiento y la figura de resultados.
Las ejecuciones con más entrenamientos (02 y 04) van en la GPU (RTX 4050). Las del nivel básico (01 y 03) son pocas y caben en CPU.

## Criterios comunes (para que todo sea coherente)

- **Base:** el código de clase. Se mantienen `MSELoss`, `Adam(lr=0.001)`, `batch_size=64`, `epochs=10` y `torch.manual_seed(42)`.
- **Figura obligatoria del enunciado:** matriz de **3 filas × 10 columnas**: 1) original, 2) con ruido o reducida, 3) salida del autoencoder. Se usa la función `mostrar_resultados(...)` de `02_ruido_niveles.ipynb` (cópiala tal cual).
- **Ruido:** `torch.clamp(images + sigma * torch.randn_like(images), 0, 1)`. Se añade lote a lote en el bucle de entrenamiento. Entrada: imagen con ruido; objetivo: imagen original.
- **Reducir resolución:** `v2.functional.resize(images, [n, n], antialias=True)` aplicado al lote dentro del bucle. Entrada: imagen pequeña; objetivo: imagen original de 28×28.
- **Arquitectura de superresolución (convolucional):**
  - Encoder: `Conv2d(1→16, k=3, s=1, p=1)` + ReLU, `Conv2d(16→32, k=3, s=1, p=1)` + ReLU (mantienen el tamaño n×n porque la entrada ya es pequeña), `Flatten` y `Linear(32·n·n → 64)`.
  - Decoder: **el mismo de clase** (`Linear(64 → 32·7·7)`, `Unflatten`, `ConvTranspose2d` 7→14 y 14→28, `Sigmoid`).
- **Métrica:** MSE medio en el conjunto de test frente a la imagen original.
- **Comentarios:** en español y breves, al estilo del código de clase. El enunciado no los prohíbe.

## Reparto y calendario

### Daniel (GPU)
- [x] **Lun 23 nov:** montar el repositorio, el README y `02_ruido_niveles.ipynb` ejecutado.
- [x] **Sáb 28 nov (tarde):** `04_superres_otras.ipynb` ejecutado.
- [x] **Lun 30 nov (prácticas AA2):** revisar con Amado el `01` y unificar criterios.
- [x] **Mar 1 dic (tarde):** revisar el `03` de Amado, escribir las conclusiones de 02 y 04 y completar este README.
- [x] **Vie 4 dic:** reiniciar y ejecutar todos los notebooks de principio a fin.
- [ ] **Vie 4 dic:** preparar el guion de defensa.
- [ ] **Sáb 5 dic:** entregar (un día antes del plazo).

### Amado (CPU)
- [x] **Antes del lun 30 nov:** `01_ruido_basico.ipynb` ejecutado, con la conclusión de que el convolucional es mejor que el denso.
- [x] **Antes del mar 1 dic:** `03_superres_basico.ipynb` ejecutado (14→28 y 7→28).
- [ ] **Vie 4 dic:** leer y entender el 02 y el 04 (en la defensa os pueden preguntar por cualquier parte).

## Cómo trabajamos con Git

Cada uno toca **solo sus notebooks**, así que no hay conflictos y se puede trabajar directamente en `main`:

```bash
git pull                      # antes de empezar
git add 01_ruido_basico.ipynb
git commit -m "01: ruido básico denso vs convolucional"
git pull && git push
```

Sube los notebooks **ya ejecutados**, con las salidas y las figuras visibles. La carpeta `data/` (MNIST) no se sube.

## Requisitos

`torch`, `torchvision` y `matplotlib`, las mismas librerías que en clase.

## Resultados

Todos los valores son el MSE medio en el conjunto de test, sacados de las salidas de los notebooks.

### Eliminación de ruido

Denso vs convolucional con σ = 0.5 (`01_ruido_basico.ipynb`):

| Modelo | MSE con ruido | MSE autoencoder |
|---|---|---|
| Denso | 0.1156 | 0.0163 |
| Convolucional | 0.1156 | **0.0107** |

Convolucional según el nivel de ruido (`02_ruido_niveles.ipynb`):

| σ | MSE con ruido | MSE autoencoder |
|---|---|---|
| 0.1 | 0.0054 | 0.0028 |
| 0.3 | 0.0466 | 0.0057 |
| 0.5 | 0.1156 | 0.0107 |
| 0.7 | 0.1813 | 0.0170 |
| 1.0 | 0.2524 | 0.0271 |

### Superresolución

Convolucional con todas las resoluciones (`04_superres_otras.ipynb`). La mejora es MSE bilineal / MSE autoencoder, calculada en el notebook con los valores sin redondear:

| Caso | MSE bilineal | MSE autoencoder | Mejora |
|---|---|---|---|
| 4→28 | 0.0664 | 0.0153 | 4.3x |
| 7→28 | 0.0452 | 0.0055 | 8.2x |
| 10→28 | 0.0306 | 0.0032 | 9.6x |
| 14→28 | 0.0198 | 0.0023 | 8.8x |
| 21→28 | 0.0083 | 0.0021 | 4.0x |
| 7→14 | 0.0180 | 0.0010 | 18.6x |
| 14→56 | 0.0108 | 0.0013 | 8.1x |

Convolucional vs denso (`03_superres_basico.ipynb`):

| Modelo | Caso | MSE bilineal | MSE autoencoder | Parámetros |
|---|---|---|---|---|
| Convolucional | 14→28 | 0.0198 | **0.0023** | 512 961 |
| Denso | 14→28 | 0.0198 | 0.0080 | 334 416 |
| Convolucional | 7→28 | 0.0452 | **0.0055** | 211 905 |
| Denso | 7→28 | 0.0452 | 0.0112 | 296 784 |

### Conclusiones generales

- **El convolucional gana siempre al denso.** Con ruido tiene un 34 % menos de error con menos de la mitad de parámetros. En superresolución desde 7×7 tiene la mitad de error, también con menos parámetros.
- **Ruido:** el error crece con σ, pero el autoencoder lo reduce mucho. Desde σ = 0.3 lo baja entre 8 y 11 veces; con σ = 0.1 la entrada ya es casi limpia y solo lo reduce a la mitad.
- **Superresolución:** el autoencoder mejora la ampliación bilineal en todos los casos. Con salida 28×28, la mejora es menor en los extremos (4.3x desde 4×4 y 4.0x desde 21×21) y máxima en el intermedio (9.6x desde 10×10).
- Más resolución de entrada da menos error, pero de 14×14 a 21×21 apenas mejora (0.0023 → 0.0021) y el modelo duplica sus parámetros.

**Entorno:** los 4 notebooks se ejecutaron con Python 3.11 en GPU (RTX 4050), con la semilla 42. Los casos que se repiten entre notebooks dan el mismo resultado: σ = 0.5 da 0.0107 en el 01 y en el 02, y 7→28 y 14→28 dan 0.0055 y 0.0023 en el 03 y en el 04. Las convoluciones en GPU (cuDNN) no son deterministas, así que al volver a ejecutar puede variar la cuarta decimal aunque la semilla sea 42.
