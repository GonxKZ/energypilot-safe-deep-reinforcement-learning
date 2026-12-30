# 1. Un simulador propio, con CityLearn de juez

Aceptada el 28 de diciembre de 2026.

## Contexto

[CityLearn](https://github.com/intelligent-environments-lab/CityLearn) es el simulador con el que se suelen comparar controles de comunidades de edificios, y la física de sus baterías está publicada y probada. Para este estudio le faltan tres cosas:

- **Velocidad.** Mueve una comunidad por entorno y recorre sus edificios en Python. Un agente necesita millones de filas, y aquí se entrenan decenas de agentes a la vez.
- **Lo que se pidió de más.** Recorta las acciones que no caben y no devuelve, en cada paso, cuánto se pasaban. Ese dato es uno de los dos presupuestos de servicio.
- **El límite de la comunidad.** Mide si las casas se pasan juntas, pero no lo evita.

## Decisión

El simulador es nuestro y está en `src/energypilot/simulation`. Su núcleo, `kernel.py`, copia las ecuaciones de las baterías de CityLearn 3.10.3 y las compila con numba para mover muchas comunidades a la vez.

CityLearn hace de juez de dos maneras. La primera ya funciona: una prueba mueve la misma batería en los dos simuladores durante 2.000 filas al azar, con la batería llena, vacía, con órdenes fuera de rango y con parte de la capacidad ya gastada. Las dos energías no pueden separarse más de 10⁻⁵ kWh. La segunda está por hacer: los resultados finales se repetirán con CityLearn dentro del mismo bucle, y se publicará la diferencia.

Dos detalles no se deducen de las ecuaciones:

- El rendimiento de la batería depende de la energía que pasa, y esa energía depende del rendimiento. CityLearn lo resuelve con **dos vueltas justas**. Con otro número, los resultados no coinciden.
- Los límites de una batería se obtienen preguntando a la misma ecuación que la mueve, hasta cuatro veces seguidas. Con una sola, el límite promete una potencia que luego no circula.

## Consecuencias

- La física vive en un solo archivo, que usan el entrenamiento, la evaluación y los límites de la capa de seguridad.
- La versión de CityLearn queda fijada. Si se cambia, la prueba dice si sus ecuaciones han cambiado.
- La primera ejecución en un ordenador tarda más que las siguientes, porque numba compila el núcleo y lo guarda. La imagen de Docker ya lo lleva compilado. Donde no se puede escribir, como en un contenedor con `--read-only`, se compila cada vez.
- Los coches y los aparatos usan una ecuación más sencilla, `η·p·Δ` hasta su capacidad, que se comprueba con cuentas hechas a mano.

## Lo que se descartó

- **Entrenar dentro de CityLearn**, por lento.
- **Escribir el núcleo en C++.** Numba compila desde Python, sin otro lenguaje ni otra herramienta para construir el paquete.
- **El confort térmico.** Solo hay entre uno y tres meses de datos con temperatura interior, y exige otra red neuronal dentro del simulador. La climatización entra como parte de la demanda.
