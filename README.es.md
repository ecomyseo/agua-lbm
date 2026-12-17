# agua-lbm

Simulación en 3D del agua alrededor de obstáculos, con la gráfica que ya tienes. Un solo fichero de Python, sin compilador y sin CUDA.

Funciona con cualquier cosa que tenga OpenCL: NVIDIA, AMD, Intel, **también gráficas integradas**. Se escribió y se usó con la gráfica integrada de un AMD Ryzen 5 5600GT.

![Estela detrás de una columna redonda](docs/cylinder.gif)

## Instalar

```bash
pip install -r requirements.txt
python examples/cylinder.py      # simula y crea cylinder.gif
python tests/check.py            # comprobaciones físicas
```

## Usar

Le das los obstáculos como una matriz de vóxeles `[z, y, x]` (verdadero = sólido) y te devuelve el agua y la fuerza.

```python
import numpy as np
import agualbm

solido = np.zeros((20, 96, 256), bool)   # 2,5 m de calado, 12 m de ancho, 32 m de largo
solido[:, 40:56, 64:80] = True           # una columna cuadrada de 2 m

r = agualbm.simulate(solido, dx=0.125, speed=2.0, seconds=80)

r.mean     # velocidad media en 3D, m/s
r.frames   # fotos de un corte horizontal, para hacer animaciones
r.force    # empuje y fuerza lateral sobre los obstáculos, N
```

## Qué lleva dentro

- Lattice-Boltzmann D3Q19 con colisión BGK.
- Turbulencia con el modelo de Smagorinsky.
- Obstáculos y lecho sin deslizamiento (rebote a media celda).
- Superficie como tapa rígida sin rozamiento.
- Entrada a velocidad fija, salida con capa amortiguadora, lados periódicos.
- Fuerzas por intercambio de cantidad de movimiento.

## Límites

- **No hay olas ni subida del agua**: la superficie es una tapa. Solo es razonable con números de Froude bajos.
- El número de Reynolds efectivo está muy por debajo del de un río real y no hay función de pared.
- Los obstáculos son vóxeles: las caras curvas o inclinadas salen escalonadas.
- Sirve para **comparar formas entre sí** y ver estelas y remolinos. **No es una herramienta de cálculo validada** y no sustituye a un ensayo de laboratorio ni a un ingeniero.

## En qué se basa

No se ha copiado código de otro simulador. Sigue métodos publicados por Bhatnagar, Gross y Krook (1954), Qian, d'Humières y Lallemand (1992), Smagorinsky (1963), Hou et al. (1996), Ladd (1994) y Krüger et al. (2017). Las referencias completas, con sus enlaces, están en [README.md](README.md#based-on).

Funciona sobre [PyOpenCL](https://github.com/inducer/pyopencl), de Andreas Klöckner y colaboradores, y [NumPy](https://numpy.org). Si necesitas un LBM en GPU rápido y completo, mira [FluidX3D](https://github.com/ProjectPhysX/FluidX3D), de Moritz Lehmann; agua-lbm no deriva de él.

El código se escribió con la ayuda de un asistente de IA (Claude, de Anthropic).

## Licencia

[MIT](LICENSE). Gratis para cualquier uso.
