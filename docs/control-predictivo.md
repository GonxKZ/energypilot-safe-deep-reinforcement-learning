# El control predictivo

`mpc` decide la potencia de las baterías y los aparatos mirando un día por delante. En cada fila busca el plan más barato para las 24 horas siguientes, hace la primera fila de ese plan y, en la siguiente, vuelve a planificar con lo que haya pasado. A esto se le llama control predictivo (MPC, por sus siglas en inglés).

El plan sale de un **problema lineal**: unas incógnitas, un coste que las suma multiplicadas por precios y unas condiciones que también son sumas. Se resuelve uno por comunidad y por fila con [HiGHS](https://github.com/ERGO-Code/HiGHS), un programa libre. La [séptima decisión](decisiones/0007-problema-lineal-con-highs.md) explica por qué este y por qué sin números enteros.

El código está en dos archivos: `controllers/_program.py` tiene el problema, y `controllers/mpc.py` dice qué se mete en él y qué orden sale. Los nombres de este documento son los suyos.

## Qué sabe del futuro

Lo que le diga el pronóstico, y nada más. Pide las próximas filas con `view.outlook` sin saber quién las ha pronosticado, así que el mismo control sirve para tres preguntas: con `persistence` repite lo del día anterior, con `perfect` conoce el futuro y dice cuánto se podría ganar, y con un pronóstico a medias dice cuánto vale pronosticar mejor.

De la vista lee lo demás: la energía de cada batería, quién está enchufado y qué pide, los límites, el pico que ya se ha hecho este mes, el precio del pico y el del desgaste. Cambiar la tarifa no obliga a tocar sus ajustes.

## Las incógnitas

Todas valen cero o más. Hay una por cada fila del horizonte y cada casa, y las de los aparatos, además, una por aparato:

| Nombre | Qué es |
|---|---|
| `charge`, `discharge` | kW que entran en la batería y que salen de ella |
| `stored` | kWh que tiene la batería al acabar la fila |
| `bought`, `over` | kW que compra la casa: hasta su límite y por encima de él |
| `sold` | kW que vende |
| `wasted` | kW de sol que nadie aprovecha. Solo se usa si hay un límite para vender |
| `taken`, `given` | kW que entran en un aparato y que devuelve |
| `held` | kWh que tiene el aparato al acabar la fila. En la última de una estancia, los que traerá el siguiente |
| `missing` | kWh que le faltan cuando se va |
| `peak` | kW del pico de la casa. Una para este periodo de facturación y otra para el siguiente |
| `excess` | kW por encima del límite de la comunidad. Una por fila |

Para cargar y descargar hay dos incógnitas en vez de una con signo, porque el rendimiento funciona al revés en cada sentido: al cargar llega menos de lo que se toma, y al descargar sale más de lo que se recibe.

## El problema

En las fórmulas, h son las horas que dura una fila (`step_hours`), y η, el rendimiento: en un aparato, el suyo (`device_efficiency`); en la batería, la raíz del de ida y vuelta (`battery_efficiency`).

```text
el menor   h · Σ ( buy · bought + (buy + excess_price) · over - sell · sold )       la energía
coste de   + h · Σ wear_price · ( charge + discharge + given )                      el desgaste
           + peak_price · Σ peak                                                    el pico de cada periodo
           + missing_price · Σ missing + h · excess_price · Σ excess                lo que se deja sin dar
           - final_price · Σ stored[última fila]                                    lo que queda guardado
           + h · EARLY · Σ k · ( charge + discharge + taken )                       deshace los empates

balance    bought + over - sold - wasted = load_kw - pv_kw + charge - discharge + Σ ( taken - given )
battery    stored[k] = kept_charge · stored[k-1] + h · ( η · charge - discharge / η )
curve      charge ≤ battery_kw · ( nivel + pendiente · kept_charge · stored[k-1] / battery_capacity_kwh )
device     held[k] = held[k-1] + h · ( η · taken - given / η ) + missing
peak       bought + over - sold ≤ peak
community  - community_export_kw ≤ Σ ( bought + over - sold ) ≤ community_import_kw + excess
```

Las palabras de la izquierda son las filas de la matriz en `_program.py`. Además, cada incógnita tiene sus topes:

- `stored` va de la reserva a la capacidad que le queda a la batería. Si la batería ya está por debajo de la reserva, no se le pide que suba.
- `bought` llega hasta el límite de la casa. Lo que pase de ahí va en `over`, que cuesta `excess_price` (10 por kWh) más. Por eso siempre hay un plan: una demanda mayor que el límite sale cara, pero no deja el problema sin solución.
- `taken` y `given` valen cero si no hay nadie enchufado.
- Al irse un aparato, su energía tiene que llegar a lo que pidió. Lo que falte lo pone `missing`, que cuesta `missing_price` (5 por kWh), la mitad que pasarse de un límite: antes se deja un coche a medias que se dispara la protección de la comunidad.
- `peak` no baja de lo que ya se paga: el pico mínimo de la tarifa y, en este periodo, el que la casa ya ha hecho. Hasta ahí, comprar no encarece el pico.

Tres detalles que no se ven en las fórmulas:

- **La matriz no cambia nunca.** Solo depende de los equipos. Si un coche se va y llega otro, cambian los topes, no las filas. Así el resolvedor empieza cada vez por la solución de la fila anterior, que se parece mucho a la nueva.
- **El final del día no es el final.** Lo que queda en la batería vale `final_price`: la mediana del precio de las próximas horas multiplicada por `final_value`, 0,9. Sin eso, cada plan acabaría vaciándola. Y a quien siga enchufado después del horizonte se le pide la energía con la que aún llegaría a tiempo.
- **Los empates se deshacen.** Con el mismo precio a las dos y a las tres da igual cuándo cargar, y el resolvedor elegiría cualquiera. `EARLY` añade una cienmilésima por kWh y fila de espera, así que gana lo que se hace antes y la decisión es repetible.

## Los cargadores que no arrancan

Un cargador no da menos de su potencia mínima (`device_least_kw`): o está parado o pasa de ahí. Un problema lineal no puede decir «o». Si se le deja, reparte la carga en trozos que el cargador nunca haría, y el coche se va sin ellos.

`Program.solve` lo arregla por pasadas:

1. Resuelve el problema sin saber nada del mínimo.
2. Busca las filas en las que `taken` ha quedado entre cero y el mínimo. En cada estancia, suma lo que cargan entre todas y mira cuántas filas al mínimo llena esa energía.
3. Enciende ese número de filas, empezando por las que más cargaban, y apaga las demás. Encender es subir el tope de abajo de `taken` hasta el mínimo, y apagar, bajar el de arriba a cero.
4. Vuelve a resolver con esos topes. Si aparecen filas nuevas a medias, repite.

En cada pasada quedan menos filas por decidir, así que siempre termina. El resultado no es siempre el mejor posible. La forma exacta de escribir el «o» es una variable entera por fila y cargador. Comparado con ella en las mismas 668 decisiones, el plan de las pasadas cuesta igual en la mitad, un 0,2 % más en el percentil 95 y un 1,4 % más en la peor. En la factura de la semana, la diferencia es del 0,4 %: 40,86 en vez de 40,71 por vivienda.

## Del plan a la orden

La batería no recibe la potencia del plan, sino un **suelo**. Si el plan compra de la red mientras la batería aún podría dar más, es que está guardando energía a propósito, y el suelo es la potencia planeada. Si no, el suelo es la descarga máxima. Por encima, el inversor sigue al contador de la casa y corrige lo que el pronóstico haya fallado dentro de la fila. Si el ajuste `output` vale `power`, hace justo lo que dice el plan, y así se mide cuánto se pierde.

Los aparatos reciben la potencia del plan tal cual.

## Si no hay plan

El resolvedor puede rendirse: porque pasa de `most_iterations` o porque un dato no es un número. Entonces `mpc` sigue con la fila que toca del último plan, si aquel plan ya conocía a quien está enchufado. Si no, hace lo mismo que `self-consumption`. En los dos casos lo cuenta en `failures` y lo escribe en el registro de avisos.

## Qué simplifica

| El plan supone | En la física |
|---|---|
| La batería rinde a cualquier potencia lo mismo que a la máxima | Rinde distinto según la potencia (`efficiency_curve`) |
| La batería admite la carga que dice `charge_curve` en los ajustes | Cada batería tiene su curva, y la vista no la enseña |
| Una batería quieta no pierde nada | Pierde un poco cada hora (`self_discharge_per_hour`), y capacidad con el uso (`capacity_loss`) |
| La potencia de la batería es la del plan durante toda la fila | El inversor sigue al contador y corrige lo que falla el pronóstico |
| Los límites de la casa y de la comunidad no van a cambiar, y no habrá cortes | Pueden cambiar en cualquier fila |
| Cargar y descargar a la vez es posible, aunque casi nunca convenga | La orden lleva la diferencia. Se cuentan las filas en que pasa, en `overlaps` |

Estas son las facturas de la comunidad inventada: cuatro escenarios de una semana, con cuatro viviendas en cada uno y filas de una hora. Es dinero sin moneda, por vivienda y semana, y solo sirve para comparar unas filas con otras:

| Control | Con `persistence` | Con el futuro conocido |
|---|---:|---:|
| `idle` | 69,72 | |
| `self-consumption` | 49,90 | |
| `tuned-rule` | 43,09 | |
| `mpc` | 40,86 | 38,89 |
| `mpc`, con `power` en `output` | 41,89 | 38,90 |
| `mpc`, con un horizonte de 12 horas | 40,50 | 38,92 |
| `mpc`, con un horizonte de 48 horas | 40,91 | 38,79 |
| `window-lp`, la semana entera de una vez | | 38,63 |

- **Lo caro es el pronóstico.** Con el futuro conocido, `mpc` paga un 4,8 % menos. Planificar la semana entera, en vez de día a día, solo baja otro 0,7 %. Con filas de un cuarto de hora, el pronóstico pesa más: `mpc` cuesta 42,03 con `persistence` y 38,12 con el futuro conocido, y `tuned-rule`, 42,61.
- **Mirar más lejos con un mal pronóstico no ayuda.** Con `persistence`, 12 horas salen mejor que 24; con el futuro conocido, al revés. El valor de serie se queda en 24: elegirlo con estas cuatro semanas sería ajustarlo a la prueba.
- **Seguir al contador vale un 2,5 %.** Es la diferencia con poner `power` en `output`. Desaparece si se conoce el futuro, porque entonces no hay nada que corregir.
- **El rendimiento fijo es prudente.** Al ejecutar en el simulador el plan de `window-lp`, la factura sale entre un 0,3 y un 0,6 % por debajo de la prevista, porque la batería rinde más a media potencia que a la máxima. No se ha medido cuánto ganaría un plan que conociera esa curva.

## Cuánto tarda

Tiempo de procesador por decisión, en una comunidad de cuatro viviendas con un coche y un electrodoméstico cada una:

| Horizonte | Mediana | Percentil 95 | La primera |
|---|---:|---:|---:|
| 24 filas de una hora | 1,6 ms | 5,4 ms | 24 ms |
| 96 filas de un cuarto de hora | 4,7 ms | 35,9 ms | 16 ms |

Se midió el 30 de diciembre de 2026 en una máquina de GitHub con un Intel Xeon 6975P-C, que iba a 2,7 GHz en la primera fila y a 3,6 en la segunda. Se repite con:

```bash
uv run python -m tests.controllers.decision_time
```

- La primera decisión es más lenta porque monta el problema. La de 24 filas, además, carga HiGHS.
- El percentil 95 lo ponen las pasadas. De media hacen falta 1,6 con 24 filas y 3 con 96, pero la peor decisión necesitó 8 y 33. Con una sola pasada, el percentil 95 sería de 1,6 y 5,4 ms.
- Seguir desde la solución anterior baja la mediana de 3,0 a 1,4 ms con 24 filas, y de 12,6 a 4,4 con 96.

## Los planes que conocen el futuro

Tres piezas de `src/energypilot/oracles` calculan un plan sabiendo todo lo que va a pasar. Nadie puede hacer eso en una casa, así que no compiten con los controles: dicen cuánto queda por ganar. `controllers/follow.py` ejecuta sus planes en el simulador persiguiendo la **energía** planificada, y no la potencia, para que un error pequeño en una fila no se arrastre a las siguientes.

- **`window-lp`** es el mismo problema con todas las filas del escenario a la vez, y un pico por cada periodo de facturación. Aquí la curva de carga, la autodescarga y los límites de cada fila son los del escenario. Al ejecutarlo, la factura se aparta de la prevista menos de un 1 %, también en un año entero. Con cuatro viviendas y filas de una hora, una semana tarda décimas de segundo, y un año, 25 segundos. Con filas de un cuarto de hora, el año tarda 5 minutos y ocupa 2,9 GB de memoria.
- **`dynamic-program`** prueba, hacia atrás desde el final, qué potencia conviene con cada nivel de energía: 129 niveles y 81 potencias. Usa la física exacta, pero solo vale para una batería sola. Si hay aparatos, límites o precio del pico, se niega y dice por qué. Con una batería de rendimiento constante, los dos tienen que coincidir, y una prueba lo comprueba.
- **`best-plan`** ejecuta `window-lp` y `mpc` con el futuro conocido, y se queda en cada escenario con el que haya salido más barato. No es una cota matemática: es el mejor plan que sabemos hacer. Casi siempre gana `window-lp`, por un 0,7 % en una semana y hasta un 3,4 % en tres meses.
