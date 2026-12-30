# Sesiones de coche de Noruega: `norway-sessions`

Cada vez que alguien enchufó su coche en doce sitios residenciales de Noruega: cuándo llegó, cuándo se fue y cuánta energía cargó.

| | |
|---|---|
| Origen | [Zenodo, registro 13896176](https://zenodo.org/records/13896176) |
| Licencia | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): hay que citar a la autora y decir qué se ha cambiado |
| Cómo se cita | Sørensen, Å. L. (2024): *Data files: Electric vehicle charging dataset with 35,000 charging sessions from 12 residential locations in Norway*. Zenodo. <https://doi.org/10.5281/zenodo.13896176> |
| Artículos | los datos, en [Data in Brief 57, 110883](https://doi.org/10.1016/j.dib.2024.110883); el método con el que se estiman las baterías, en <https://doi.org/10.1016/j.segan.2023.101195> |
| Tamaño | 3,1 MB: dos de los archivos del registro. 35.377 sesiones de 267 usuarios, de febrero de 2018 a agosto de 2021 |

## Qué se usa

| Archivo | Columnas | Para qué |
|---|---|---|
| `Dataset1_charging_reports.csv` | `user_id`, `plugin_time`, `plugout_time`, `energy_session` | cuándo está el coche en casa y cuánta energía se lleva |
| `Dataset2_user_predictions.csv` | `charging_power`, `battery_capacity` | la potencia del cargador y el tamaño de la batería |

**La potencia y la capacidad no están medidas.** Las estiman los autores a partir de las sesiones de cada usuario: la potencia, de la sesión que cargó más deprisa; la capacidad, de la que cargó más.

## Qué se cambia

El año de las casas y el de las sesiones no coinciden, así que las fechas se llevan de uno a otro:

1. Se toma un año de cada usuario, desde el primer lunes de agosto que tenga. Se mueven semanas enteras: un lunes sigue siendo lunes y la estación es la misma. Si el año se queda sin datos antes de acabar, se completa con los del año anterior.
2. La conexión va desde la primera hora entera después de llegar hasta la última antes de irse. Si no hay ninguna hora entera, la sesión se descarta. Entre dos sesiones queda al menos una hora libre.
3. Todos los coches quieren irse al 80 % de su batería. La energía con la que llegan es la que les falta para llevarse lo que midió el cargador, con un mínimo del 5 % de la batería.
4. El cargador tiene la potencia estimada, con un máximo de 7,4 kW (una fase de 32 A, lo que tenía la mayoría según el artículo) y un mínimo de 1,4 kW (6 A, con menos un coche no carga). Un 5 % de la energía se pierde al cargar.

Un banco solo lleva las sesiones que caben enteras entre su primera decisión y la última.

## Defectos

- **Dos usuarios de entrenamiento no tienen potencia ni capacidad**, `OSL_S_KT143` y `OSL_T_12`. Se quedan fuera, y de los 78 que tiene esa partición se usan 76.
- **38 sesiones no dicen cuándo acabaron.** Se descartan.
- **Una de cada nueve sesiones no llena ni una hora entera**, y se pierde. Con pasos de 15 minutos serían muchas menos.
- **Hay sesiones que nadie puede cumplir**: un 15,6 % de las que entran en los bloques de entrenamiento, un 13,3 % en validación y un 14,8 % en prueba. Al quedarse con las horas enteras se pierde parte de la conexión, y a veces no da tiempo ni a plena potencia. El banco dice hasta dónde se puede llegar (`reachable_kwh`), y lo que falta por encima de eso se cuenta aparte, porque no es un fallo del control.

El estudio previo contó esas sesiones en cuatro usuarios durante un año: 74 de 865, un 8,6 %. Una prueba lo repite y sale igual. Aquí esos mismos usuarios tienen 78 de 801, por dos cambios. El cargador no pasa de 7,4 kW. Y no se mezclan dos años: si un usuario tenía sesiones en mayo de un año y del siguiente, el estudio ponía las dos en el mismo mayo. En entrenamiento le pasaba a 56 de los 76 usuarios, y en esos meses el coche venía 4,9 veces por semana en vez de 3,4.

## Reparto

Hay 129 usuarios con nueve meses o más. Se ordenan por el SHA-256 de `energypilot/v1/noruega/` y su nombre, y se cortan por el 60 y el 80 %: 78, 26 y 25.

| Partición | Usuarios | Sesiones que tocan los bloques | Enteras | kWh por coche y semana |
|---|---|---|---|---|
| Entrenamiento | 76 | 5.325 | 4.785 | 35,4 |
| Validación | 26 | 608 | 459 | 27,2 |
| Prueba | 25 | 859 | 705 | 30,2 |

## Límites

- Que un californiano enchufe el coche a las mismas horas que un noruego es una suposición.
- Tres de los doce sitios tienen sesiones de la pandemia, desde marzo de 2020, cuando los horarios eran otros.
- Nadie midió cuánta energía traía el coche. Que quiera irse al 80 % también es una suposición: si alguien solo quería un poco, aquí se cuenta como que lo necesitaba.
- El control sabe la hora de salida desde que el coche llega, como si el usuario la dijera siempre y acertara.
