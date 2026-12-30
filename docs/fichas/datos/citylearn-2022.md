# Viviendas de California: `citylearn-2022`

Un año por horas de 17 casas unifamiliares de Fontana, California: lo que gasta cada una, el sol de su tejado, el tiempo, el precio de la electricidad y el CO₂. Es el conjunto del concurso CityLearn Challenge 2022.

| | |
|---|---|
| Origen | [CityLearn 3.10.3](https://github.com/citylearn-project/CityLearn/tree/bbfdea837ee63d15f924c1790f43b1388c0002b2/data/datasets/citylearn_challenge_2022_phase_all), carpeta `citylearn_challenge_2022_phase_all`, por el commit de esa versión |
| Licencia | CC0 1.0: se puede usar para todo, también sin citar. Está en el [registro de DataCite](https://api.datacite.org/dois/10.18738/T8/0YLJ6Q) |
| Cómo se cita | Nweye, K., Siva, S. y Nagy, G. Z. (2023): *The CityLearn Challenge 2022*, versión 1.1. Texas Data Repository. <https://doi.org/10.18738/T8/0YLJ6Q> |
| Tamaño | 21 archivos, 7,0 MB. 8.760 filas de una hora |
| Fechas | de agosto de 2016 a julio de 2017, según la tabla A.6 de [CityLearn v2](https://arxiv.org/abs/2405.03848) |

## Qué se usa

| Archivo | Columna | Para qué |
|---|---|---|
| `Building_N.csv` | `non_shiftable_load` | la demanda que nadie controla, en kWh por hora |
| `Building_N.csv` | `solar_generation` | el sol, en Wh por cada kW instalado. Se multiplica por la potencia del tejado, 4 o 5 kW, que está en `schema.json` |
| `weather.csv` | `outdoor_dry_bulb_temperature` | la temperatura |
| `carbon_intensity.csv` | `carbon_intensity` | kg de CO₂ por kWh |

El precio no se usa: cada escenario sortea su tarifa. De las baterías se toma el tamaño (6,4 kWh y 5 kW) y no sus curvas, que son las que trae CityLearn por defecto.

## Defectos

- **Tres viviendas no valen y no entran en ningún banco.** La demanda de `Building_12` y de `Building_15` es en realidad una señal solar: sube y baja con el sol de las demás casas. El sol de `Building_14` y el de `Building_15` está averiado: dan 493 y 29 kWh al año por kW instalado, y las casas sanas, entre 1.222 y 1.803.
- **`Building_7` está casi a cero el 13 % de las horas.** Se usa, porque lo demás es normal.
- **Las columnas `*_predicted_*` no son pronósticos.** Son el valor exacto de 6, 12 y 24 horas después. Usarlas sería ver el futuro, así que no se leen.
- **El tiempo no es el de esos días.** Es el de un año típico de una estación cercana, según el [artículo del concurso](https://proceedings.mlr.press/v220/nweye23a.html). La temperatura y la demanda de una misma fila no tienen por qué corresponderse.
- **La primera fila es la última hora de un domingo.** La fila 1 empieza el lunes 1 de agosto. Lo dice la columna `day_type`, coincide con el calendario de 2016 y se nota en la demanda de los fines de semana.
- **El reloj no está documentado.** Sigue la hora local con horario de verano y no se sabe si cada marca es el principio o el final de su hora. Puede haber una hora de diferencia entre la tarifa y la demanda.

## Reparto

| Partición | Viviendas | Días de cada mes |
|---|---|---|
| Entrenamiento | 5, 6, 7, 9, 11 y 17 | 1 a 13 |
| Validación | 1, 3, 10 y 13 | 15 a 20 |
| Prueba | 2, 4, 8 y 16 | 22 a 28; en febrero, 22 a 27 |

Ninguna vivienda se parece demasiado a otra de otra partición: la correlación más alta de sus demandas, hora a hora, es de 0,49. Por qué se reparte así está en [la decisión 4](../../decisiones/0004-reparto-y-candado.md).

## Límites

- Son catorce casas nuevas del mismo barrio, construidas para gastar poco y con placas. No representan a las viviendas de California, y menos a las de otro sitio.
- Es un solo año y el mismo tiempo para todas. Un resultado con este conjunto no dice nada de un año más frío o con menos sol.
- El sol es medido o calculado, pero no trae ningún pronóstico. El que usan los controles se fabrica con un error parecido al de un servicio real: está en [datos.md](../../datos.md#pronósticos).
