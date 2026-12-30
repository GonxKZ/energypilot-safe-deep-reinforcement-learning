# Comunidad de Portugal: `pt-rec-30`

Una comunidad de energía de 30 miembros, 24 viviendas y 6 comercios, durante 2023 y 2024 y por cuartos de hora. **La comunidad es inventada**: sus autores la montaron con piezas reales, como el precio del mercado, el tiempo y los ciclos de lavadoras y lavavajillas de verdad.

| | |
|---|---|
| Origen | [CityLearn 3.10.3](https://github.com/citylearn-project/CityLearn/tree/bbfdea837ee63d15f924c1790f43b1388c0002b2/data/datasets/pt_rec_30), carpeta `pt_rec_30`, por el commit de esa versión |
| Licencia | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) para lo que hicieron sus autores. Lo que viene de otros conserva sus condiciones, que están en [su descripción](https://github.com/citylearn-project/CityLearn/blob/v3.10.3/docs/portugal_rec_datasets.md#licence-and-attribution) |
| Licencia de los ciclos | [CC BY 4.0](https://zenodo.org/records/5063428), comprobada en el registro de REFIT, que es de donde salen |
| Cómo se cita | Fonseca y otros: *Synthetic electricity demand and flexibility datasets for Portuguese energy communities*, edición v3.4. Zenodo. DOI 10.5281/zenodo.24182353, reservado y todavía sin página. Para los ciclos: Murray, D. y Stankovic, L. (2016): *REFIT: Electrical Load Measurements (Cleaned)*. <https://doi.org/10.5281/zenodo.5063428> |
| Tamaño | 370 archivos, 83,9 MB. 70.176 cuartos de hora, desde el 1 de enero de 2023 a las 00:00 UTC |

Se descarga entero porque sus archivos se nombran unos a otros. Hoy solo se usan los aparatos.

## Qué se usa

| Archivo | Columnas | Para qué |
|---|---|---|
| `schema.json` | `deferrable_appliances` de cada miembro | qué aparatos tiene cada uno |
| `deferrables/*_profiles.parquet` | `load_profile`, `total_energy_kwh` | cuánta energía gasta un ciclo y a qué potencia |
| `evaluation/native_inputs/rec_30_normal/*_schedule.parquet` | `earliest_start_time_step`, `deadline_time_step` | desde cuándo puede empezar y para cuándo tiene que estar |

Los ciclos vienen de contadores de dos casas británicas, la 3 y la 5 de [REFIT](https://doi.org/10.5281/zenodo.5063428), y cada uno dice de cuál y de qué instante. **Los plazos no están medidos**: son una suposición de los autores.

## Qué se cambia

1. Un ciclo se reduce a una cantidad de energía con un plazo. Se puede partir en trozos, cosa que una lavadora de verdad no permite.
2. La potencia de un aparato es la del cuarto de hora más alto de todos sus ciclos.
3. Los instantes pasan a hora de Lisboa y los días se llevan al año de las viviendas igual que [los de los coches](norway-sessions.md#qué-se-cambia): mismo día de la semana y misma estación, solo horas enteras y una libre entre dos ciclos.

## Defectos

- **`DEF-M030-01` no está medido.** De los 19 aparatos, es el único cuyos ciclos no vienen de un contador: su programa se llama `cold_water_professional_linen_engineering_prior`. Se queda fuera y se usan 18.
- **Hay ciclos muy pequeños.** El menor gasta 0,024 kWh y el mayor, 4,54. La mediana ronda 1 kWh.
- **Los mismos ciclos de REFIT aparecen en varios aparatos**, y por eso en varias particiones. Entrenamiento usa 481 distintos, validación 128 y prueba 136. De ellos, 24 están a la vez en entrenamiento y en prueba, 20 en entrenamiento y validación y 8 en validación y prueba. No comparten ni aparato, ni día, ni plazo, así que un control no puede reconocerlos, pero la variedad es menor de lo que parece.

## Reparto

Los diez miembros con aparatos se ordenan por el SHA-256 de `energypilot/v1/appliances/` y su nombre, y se reparten seis, dos y dos.

| Partición | Miembros | Aparatos | Año de los ciclos | kWh por aparato y semana |
|---|---|---|---|---|
| Entrenamiento | 6, 9, 12, 14, 18 y 21 | 12 | 2023 | 2,78 |
| Validación | 22 y 30 | 3 | 2023 | 2,75 |
| Prueba | 2 y 26 | 3 | 2024 | 3,65 |

Una comunidad tiene cuatro casas. En validación y en prueba solo hay tres aparatos, así que uno se repite en dos de ellas.

## Límites

- Dos casas británicas no representan los hábitos de nadie más, y todos los ciclos son de 2013 a 2015.
- El plazo decide cuánto se puede ahorrar, y aquí es una suposición. Los resultados con aparatos dicen cuánto vale esa flexibilidad si alguien la ofrece, no cuánta hay.
