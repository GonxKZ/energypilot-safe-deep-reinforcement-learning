# Datos y escenarios

Las simulaciones del estudio usan viviendas, coches y aparatos de verdad. El repositorio no trae esos datos: dice dónde están, los descarga y comprueba que son exactamente los que se usaron.

La comunidad inventada de `energypilot demo` no necesita nada de esta página. Los escenarios de `configs/scenarios/`, sí.

## Descargarlos

```bash
uv run energypilot data fetch   # 94 MB, a la carpeta data/
uv run energypilot data verify  # sin red: compara cada archivo con su huella
```

Con la variable `ENERGYPILOT_DATA` van a otra carpeta. Si la descarga se corta, se repite la orden: lo que ya está bien no se pide otra vez. Los dos aceptan el nombre de una fuente detrás, para no traerlas todas.

La huella es el SHA-256 del archivo y está escrita en el repositorio. Si alguien cambia un solo byte, `verify` dice cuál es el archivo y cómo se arregla, y termina con el código 1:

```console
$ uv run energypilot data verify norway-sessions
error: data/norway-sessions/Dataset2_user_predictions.csv is not the file that was published: its SHA-256 is 1ab5de6e9e61568d8d600280c13859bc544090a6652edbb74c37b9c5b1c1438b and has to be 7596a444545b9d975821f2c61b0bf061a6d3610a1dff0f18dd5e3dc666c372fa
To put it right: energypilot data fetch norway-sessions
```

Al cargar un banco se vuelve a comprobar cada archivo que se lee. Con otra edición de los datos el programa para, en vez de dar otros números sin avisar.

| Fuente | Qué aporta | Tamaño | Licencia | Ficha |
|---|---|---|---|---|
| `citylearn-2022` | demanda, sol, temperatura y CO₂ de 17 casas de California, un año | 7,0 MB | CC0 1.0 | [ficha](fichas/datos/citylearn-2022.md) |
| `norway-sessions` | 35.377 sesiones de carga de coches en Noruega | 3,1 MB | CC BY 4.0 | [ficha](fichas/datos/norway-sessions.md) |
| `pt-rec-30` | ciclos de lavadoras y lavavajillas, dentro de una comunidad de Portugal | 83,9 MB | CC BY 4.0 en lo propio | [ficha](fichas/datos/pt-rec-30.md) |

Cada ficha dice cómo se cita, qué se usa, qué se cambia, qué defectos tiene y hasta dónde vale.

## El banco `california-2022`

Un **banco** es una lista de escenarios lista para simular. Un **escenario** junta cuatro casas, unos días seguidos y un sorteo. Cada casa tiene placas, una batería de 6,4 kWh y 5 kW, un coche y un aparato que puede esperar.

Hay ocho, uno por archivo de `configs/scenarios/`:

| Banco | Para qué | Escenarios | Días que se deciden | Casas y días |
|---|---|---|---|---|
| `train` | aprender | 720: 15 grupos de cuatro casas × 12 meses × 4 sorteos | 13 | de entrenamiento |
| `train-varied` | aprender con condiciones que cambian | 720 | 13 | de entrenamiento |
| `train-stages` | aprender de fácil a difícil | 3 × 720 | 13 | de entrenamiento |
| `validation` | elegir | 48: un grupo × 12 meses × 4 sorteos | 6 | de validación |
| `validation-varied` | elegir con condiciones que cambian | 48 | 6 | de validación |
| `e0` | casas conocidas en días de validación | 48: 4 grupos × 12 meses | 6 | casas de entrenamiento |
| `e1` | casas conocidas en días nuevos | 48: los mismos 4 grupos | 7, y 6 en febrero | casas de entrenamiento, días de prueba |
| `e2` | casas y días nuevos | 48: un grupo × 12 meses × 4 sorteos | 7, y 6 en febrero | de prueba |

`e1` y `e2` son de la prueba final y tienen un candado: construirlos da un error hasta el final del estudio. Por qué, y quién está en cada sitio, está en [la decisión 4](decisiones/0004-reparto-y-candado.md).

Delante y detrás de los días que se deciden hay 24 horas libres. Las de delante son lo que un pronóstico puede mirar cuando empieza, y las de detrás le dan horizonte hasta el final. No son de ninguna partición.

### Lo que se sortea

Cada número depende de la semilla de su escenario y de para qué es. Cambiar un ajuste no mueve los demás sorteos.

| Qué | Al entrenar | En los demás |
|---|---|---|
| Precio barato | de 0,12 a 0,28 por kWh | igual |
| Precio caro | de 1,6 a 3 veces el barato, desde las 15, 16, 17 o 18 h y durante 3, 4 o 5 horas. En la mitad de los escenarios no hay horas caras los fines de semana | igual |
| Límite de cada casa | 4,6, 5,75 o 6,9 kW | 5,75 kW |
| Límite de las cuatro juntas | de 12 a 18 kW | 14 kW |
| Parte del mes que paga el pico | de 0,15 a 1 | la que dura el bloque |
| Coche y aparato de cada casa | uno al azar de su partición | igual |
| Error del pronóstico solar | uno por día y otro por hora | igual |

Los días de entrenamiento duran siempre lo mismo. Si el pico pagara lo que dura el bloque, un agente solo habría visto un valor y no sabría qué hacer con los otros; por eso esa parte se sortea.

En los bancos con condiciones que cambian, cada casa sortea además lo que multiplica su batería (de 0,5 a 2), el rendimiento (de 0,9 a 1,05), su demanda (de 0,7 a 1,3) y su sol (de 0,5 a 1,5).

`train-stages` tiene los mismos 720 escenarios tres veces: solo con la batería, también con el coche, y con todo. Las dos primeras etapas no tienen límites ni precio del pico.

### Lo que no se sortea

- **Lo que se vierte a la red no se paga.** Así guardar el sol tiene sentido.
- **El pico** vale 4,81 al mes por cada kW, con un mínimo de 2,5 kW. Son los números de la [tarifa de capacidad de Flandes](https://www.vlaamsenutsregulator.be/elektriciteit-en-aardgas/nettarieven/capaciteitstarief) para 2027, sin IVA.
- **El desgaste** cuesta 0,06 por cada kWh que entra o sale de la batería.

Los precios no llevan moneda, porque la tarifa es inventada. Solo sirven para comparar controles entre sí.

## Ajustes

Se cambian en el archivo de la evaluación, sin tocar el código. Lo que no se nombra se queda igual, también los sorteos.

```yaml
scenario: { name: california-2022, settings: { bank: validation, wear_price: 0.03, appliance_scale: 4 } }
```

| Ajuste | Si no se escribe | Qué es |
|---|---|---|
| `bank` | `validation` | cuál de los ocho |
| `wear_price` | 0,06 | desgaste, por kWh |
| `peak_price` | 4,81 | precio del pico, por kW y mes |
| `peak_floor_kw` | 2,5 | pico mínimo que se paga |
| `home_import_kw` | lo de la tabla de arriba | un límite, una lista de la que sortea cada casa o `null` para ninguno |
| `community_import_kw` | lo de la tabla de arriba | un límite, los dos extremos de un intervalo o `null` |
| `appliance_scale` | 1 | multiplica la energía y la potencia de los aparatos |
| `car_export_kw` | 0 | lo que el coche puede devolver a la casa |

## Pronósticos

| Nombre | Qué dice | ¿Compite? |
|---|---|---|
| `persistence` | mañana será como ayer | sí |
| `history` | mezcla el último día con la media de hasta siete | sí |
| `issued` | el sol que publicó un servicio el día antes, y la demanda de `history` | sí |
| `flat` | todo seguirá como en la última medida: es no tener pronóstico | sí |
| `perfect` | lo que va a pasar | no, conoce el futuro |
| `graded` | `issued` con más o menos error | no, conoce el futuro |

Los datos de California no traen pronóstico solar, así que `issued` usa uno fabricado. Tiene dos errores, uno para la energía del día y otro para la forma de las horas, elegidos para que se parezca a los de verdad. Se han comparado con los que [Open-Meteo](https://open-meteo.com/en/docs/previous-runs-api) había dado la víspera en Austin, Burlington y Hayward, de junio de 2024 a mayo de 2026:

| Error medio, en parte del sol medio | Archivado | Fabricado |
|---|---|---|
| En total | 0,187 | 0,192 |
| Por la energía del día | 0,119 | 0,119 |
| Por la forma del día | 0,163 | 0,150 |

`issued` solo mira 24 horas por delante. Lo que hay después todavía no se había publicado, y ahí repite el día que ya conoce.

`graded` sirve para medir cuánto vale un pronóstico mejor. Su ajuste `error` es cuántas veces se equivoca lo que se equivoca `issued`: con 0 acierta siempre, con 1 es `issued` y con 2 falla el doble. Con dos números, `error: [0, 2]`, cada escenario de los bancos con condiciones que cambian sortea el suyo.

## Cuánto tarda y cuánto ocupa

Medido en un portátil con el procesador limitado a 10 W, que iba a 1,4 GHz. En uno sin ese límite será menos:

| Banco | Tarda | Ocupa | Llega a ocupar el proceso |
|---|---|---|---|
| `train` o `train-varied` | de 26 a 30 s | 136 MB | 460 MB |
| `train-stages` | 87 s | 409 MB | 810 MB |
| los de 48 escenarios | de 1 a 4 s | 5 MB | 140 MB |

## Añadir

**Una fuente** es un archivo en `src/energypilot/sources/` con la dirección, el tamaño y el SHA-256 de lo que descarga, su licencia y cómo se cita. `norway_sessions.py` es el ejemplo más corto. Solo esa carpeta puede usar la red.

**Un banco** es un archivo en `src/energypilot/scenarios/` y otro en `configs/scenarios/`. Las pruebas de `tests/scenarios/test_leaks.py` lo recorren solas y piden esto:

- que termine en `sealed(bank)`, para que el candado valga también para él;
- que use las semillas de su partición y que el nombre de cada escenario acabe en las cinco cifras de la suya;
- que no comparta casas, días, coches ni aparatos con otra partición.

Las piezas ya están hechas y no dependen de las casas de California: `_sessions.py` (coches), `_appliances.py` (aparatos), `_draws.py` (sorteos) y `_stays.py` (pasar fechas a filas, también con pasos de 15 minutos).

## Límites

- Se juntan casas de California, coches de Noruega, lavadoras de dos casas británicas y una tarifa inventada. **Nadie vive así.** Sirve para comparar controles en las mismas condiciones, no para decir cuánto ahorraría una familia.
- Solo hay catorce casas buenas y un año. Los cuatro sorteos de `validation` y `e2` cambian la tarifa, el coche y el aparato, no las casas ni el tiempo.
- El error del pronóstico es igual todo el año y no depende del tiempo que haga. Uno de verdad falla más los días de nubes.
