# 4. El reparto se decide antes de entrenar y la prueba tiene candado

Aceptada el 30 de diciembre de 2026.

## Contexto

Un control puede salir bien en la tabla final por haber visto antes lo que se le pregunta. Pasa sin querer: una vivienda que está en dos sitios, un pronóstico que mira un día que no le toca, o alguien que ajusta algo, mira el resultado de la prueba y vuelve a ajustar. Después no hay forma de notarlo en los números.

Para evitarlo se separan los datos en tres particiones: con la de **entrenamiento** se aprende, con la de **validación** se elige y la de **prueba** se mira una vez, al final. Aquí no basta con separar viviendas, porque cada escenario junta cosas de varias fuentes.

## Decisión

### Qué se reparte

Se reparten por separado las viviendas, los días, los usuarios de coche, los aparatos y las semillas de los sorteos.

![Un mes tiene 13 días de entrenamiento, uno libre, seis de validación, otro libre y siete de prueba. Las viviendas, los coches, los aparatos y las semillas también se reparten. Un banco de prueba solo se construye a través del candado.](../diagramas/particiones.svg)

| Qué | Entrenamiento | Validación | Prueba |
|---|---|---|---|
| Viviendas de California | 5, 6, 7, 9, 11 y 17 | 1, 3, 10 y 13 | 2, 4, 8 y 16 |
| Días de cada mes | 1 a 13 | 15 a 20 | 22 a 28 |
| Usuarios de coche | 78 | 26 | 25 |
| Miembros con aparatos | 6, 9, 12, 14, 18 y 21 | 22 y 30 | 2 y 26 |
| Año de los ciclos de los aparatos | 2023 | 2023 | 2024 |
| Semillas | 0 a 9.999 | 10.000 a 19.999 | desde 50.000 |

El día 14 y el 21 no son de nadie, y tampoco los que quedan después del 28. Hacen falta 24 horas libres delante de cada bloque porque un pronóstico empieza mirando el día anterior: así nunca lee un día de otra partición. Detrás hacen falta otras 24 para que un control que planifica un día tenga precios hasta el final. En febrero la prueba tiene seis días, para que quede uno libre antes de marzo.

Los usuarios y los miembros se ordenan por el SHA-256 de su nombre y se cortan por el 60 y el 80 %. Nadie elige quién va a cada sitio y cualquiera puede repetirlo. Las viviendas sí se eligieron mirando los datos, porque solo hay catorce buenas: de todas las formas de separarlas en seis, cuatro y cuatro, se tomó la que deja los tres grupos más parecidos en consumo, pico, sol y horario.

El reparto está en `src/energypilot/scenarios/splits.json`. Lo calculó el estudio previo, y por eso sus claves están en español: las huellas que lleva dentro se calcularon con esos nombres. Una prueba lo rehace desde las reglas.

### Qué cambia en cada banco

Un **banco** es una lista de escenarios lista para simular. Los de prueba van cambiando una cosa cada vez:

| Banco | Viviendas, coches y aparatos | Días |
|---|---|---|
| `e0` | los de entrenamiento | los de validación |
| `e1` | los de entrenamiento | los de prueba |
| `e2` | los de prueba | los de prueba |

`e0` y `e1` usan **a propósito** gente que las políticas ya conocen. Si `e1` cambiara también los coches, no se sabría si un control empeora por la semana o por el coche. Es la única excepción, y la prueba que busca repeticiones la lleva escrita por su nombre.

### El candado

Todo lo que construye un banco termina en `sealed(bank)`, de `scenarios/_gate.py`. Con uno de entrenamiento o validación no hace nada. Con uno de prueba da un error que dice cuál es la orden final, salvo dentro de `test_split_open(...)`:

- `"check"` es para comprobar el banco: tamaños, balances y que no comparte nada con los demás. Sale **con todos los precios a NaN**, que es un valor que contagia cualquier cuenta. Nadie puede calcular un coste con él sin darse cuenta.
- `"final"` es para la orden final y lo da entero. Antes exige que `results/final/selection.json`, donde está todo lo elegido, esté confirmado en Git y sin cambios. Cada apertura deja una línea en `results/final/openings.jsonl` con la fecha, el commit y la orden.

## Consecuencias

- `tests/scenarios/test_leaks.py` recorre todos los archivos de `configs/scenarios/`. No se fía de los nombres: identifica cada día por su clima y su CO₂, cada coche por su capacidad y cada aparato por su energía. Un banco nuevo queda comprobado al añadir su archivo.
- Cuatro viviendas de prueba forman una sola comunidad. `e2` sirve para comparar controles entre sí, no para hablar de cualquier vivienda.
- Una sesión de coche que empieza antes del bloque o termina después se queda fuera, porque nadie podría responder por ella entera. Se pierde una de cada diez en entrenamiento y una de cada cuatro en validación, que tiene bloques más cortos.
- El candado protege de los descuidos. Quien quiera saltárselo puede hacerlo: el código es público. Lo que deja es rastro, porque la selección y las aperturas están en Git.
- Los ciclos de los aparatos salen de solo dos casas del conjunto REFIT, y algunos se repiten entre particiones aunque el aparato sea otro. Está contado en [su ficha](../fichas/datos/pt-rec-30.md).

## Lo que se descartó

- **Repartir solo las viviendas o solo los días.** Un control que ha visto esa semana en otra casa conoce ya el tiempo que hizo, y las 17 viviendas comparten el mismo.
- **Validación cruzada**, que va rotando los grupos. Multiplica lo que cuesta entrenar, y al final no queda nada que nadie haya mirado.
- **Una partición de prueba con contraseña o fuera del repositorio.** Los datos son públicos, así que no esconde nada, y sin ella nadie podría repetir el estudio.
- **Un aviso en vez de un error** al construir un banco de prueba. Los avisos se dejan de leer.
