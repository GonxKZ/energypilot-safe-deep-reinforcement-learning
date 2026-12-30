# Entorno de aprendizaje

Este documento explica lo que hay entre el simulador y quien aprende: qué números ve una política, qué dicen los suyos, cómo se parten los escenarios para aprender y cómo se guarda lo que pasó. Al final está cómo se comprueba el simulador con CityLearn y cuánto tarda cada cosa. Las fórmulas de la física y de la recompensa están en [la formulación](formulacion.md).

| Carpeta | Qué hace |
|---|---|
| `environment/` | La observación, las formas de la acción, las ventanas de aprendizaje y el entorno de Gymnasium |
| `episodes/` | Los registros de episodios, en Parquet |
| `judge/` | Las mismas comunidades, movidas por CityLearn |

## Una fila

![El agente da unos números a WindowEnv. ActionCodec los convierte en una orden. play_row pide al simulador lo que harían los equipos y lo que cabe, el filtro decide qué se ejecuta, el simulador mueve la física y el filtro ve el resultado. Después se cuentan el dinero y el gasto. Si la ventana acaba, la comunidad empieza otra. El entorno mira la fila siguiente y devuelve la transición.](diagramas/una-fila.svg)

El entorno no tiene un bucle propio. Llama a `play_row`, la misma función por la que pasan todos los controles cuando se evalúan, así que una política aprende con la misma física, el mismo filtro y las mismas cuentas con las que después se la mide.

```python
import torch

from energypilot.environment.windows import EnvironmentSettings, build_environment
from energypilot.forecasting.persistence import Persistence
from energypilot.registry import Choice

bank = Choice(name="synthetic", settings={"scenarios": 4, "days": 10}).make("energypilot.scenarios")
env = build_environment(EnvironmentSettings(), bank, Persistence(bank), seeds=[0, 1])

obs = env.observer.encode(env.state)  # 16 comunidades, 4 viviendas y 57 números
step = env.step(torch.zeros(16, 4, 3))  # un número para la batería, otro para el coche y otro para el aparato
print(step.reward.shape, step.cost.shape, step.cut)
```

Cada semilla es una red, y cada red tiene ocho comunidades. `step` devuelve lo que había antes, lo propuesto, la recompensa, el gasto de cada presupuesto y lo que hay después.

## Qué ve la política

Un vector por vivienda. Con un coche y un electrodoméstico, y con los ajustes de siempre, son 57 números:

| Grupo | Nombres | Qué son | Se dividen entre |
|---|---|---|---|
| Calendario | `hour_sin`, `hour_cos`, `year_sin`, `year_cos`, `weekend` | La hora y el día del año, como seno y coseno para que las 23:00 queden al lado de las 0:00, y un 1 el fin de semana | |
| Precio | `price_now`, `price_hour_1`, `price_hour_2`, `price_hour_3`, `price_hours_4_6`, `price_hours_7_12`, `price_hours_13_24` | Lo que cuesta comprar ahora y en cada tramo, menos la media de las 24 horas siguientes | 0,25 por kWh |
| | `price_mean`, `price_sell` | Esa media, y lo que pagan por vender | 0,25 por kWh |
| CO₂ | `co2_last`, `co2_ahead` | La última medida y la media prevista para las 24 horas siguientes | 0,25 kg por kWh |
| Medidas | `load_last`, `sun_last`, `net_last`, `outdoor_last` | Demanda, sol, contador y temperatura de la fila anterior | 5 kW y 10 °C |
| Pronóstico | `load_now`, `load_hour_1`, `load_hour_2`, `load_hour_3`, `load_hours_4_6`, `load_hours_7_12`, `load_hours_13_24` | La demanda que se espera | 5 kW |
| | `sun_now`, `sun_hour_1`, `sun_hour_2`, `sun_hour_3`, `sun_hours_4_6`, `sun_hours_7_12`, `sun_hours_13_24` | El sol que se espera | 5 kW |
| Batería | `battery_charge` | Su energía, como parte de la capacidad que le queda | |
| | `battery_size`, `battery_speed` | Esa capacidad, y la potencia nominal como parte de ella | 10 kWh |
| Coche | `car_here`, `car_charge` | Un 1 si está enchufado, y su energía como parte de su capacidad | |
| | `car_lacking`, `car_hours_left` | Lo que le falta y las horas que quedan hasta la salida que declaró | 10 kWh y 24 h |
| | `car_power_needed` | La potencia media que necesita hasta entonces, sin pasar de la de su cargador | 5 kW |
| Aparato | `appliance_here`, `appliance_charge`, `appliance_lacking`, `appliance_hours_left`, `appliance_power_needed` | Lo mismo que del coche | |
| Límites | `home_room`, `community_room` | Los kW que aún podrían tomar los equipos si la demanda y el sol fueran los de la fila anterior: en la casa, y en la comunidad a repartir entre sus casas | 5 kW |
| Comunidad y pico | `community_net_last` | Lo que marcaron los contadores de la comunidad, por casa | 5 kW |
| | `peak` | El pico del periodo de facturación, o el mínimo que se paga siempre si es mayor | 5 kW |
| | `period_hours_left`, `peak_cost` | Las horas que le quedan al periodo, hasta 168, y lo que cuesta subir el pico un kW | 168 h y 5 por kW |
| Máscaras | `home_meter_lost`, `community_meter_lost`, `outdoor_lost`, `co2_lost` | Un 1 si esa medida no llegó | |

`now` es la fila que se decide. Los demás tramos se cuentan **en horas desde que ella acaba**, no en filas, así que la misma casa vista cada hora o cada 15 minutos da los mismos números.

### De dónde salen

Todo lo que no depende del control (calendario, precios, medidas, pronósticos, límites y estancias declaradas) sale de una `View`, y de ningún otro sitio. Una política no puede ver más que una regla. Lo demás (energías, contador y pico) sale del estado de la comunidad. Las dos mitades se juntan con el mismo código por tres caminos, y una prueba exige que den lo mismo:

- **Para decidir**, `look` monta la observación con la vista del momento.
- **Para aprender**, `encode` toma la primera mitad de una tabla (`FactTable`) que se calcula una sola vez, fila a fila, y se queda junto a las redes, en la gráfica si la hay. Así, la memoria del agente guarda índices y estados en vez de observaciones.
- **Para aprender de un registro**, `states_of` rehace el estado de cada fila y `encode` hace el resto.

### Media, desviación y rango

Después de dividir por una escala fija, a cada número se le resta su media y se divide entre su desviación, que no baja de 0,05. Sin ese suelo, lo que apenas se mueve al aprender parecería enorme después: con el autoconsumo, una batería de 6,4 kWh pierde unas milésimas de kWh en una semana y hasta 0,15 en un año.

- La media, la desviación y el rango (percentiles 0,1 y 99,9) se calculan jugando dos veces todo el banco: una con el autoconsumo de siempre y otra con órdenes al azar, porque una política pasa por estados así antes de haber aprendido nada.
- Solo pueden salir de un banco de entrenamiento o de uno inventado. `Scales` lleva el nombre y la huella del suyo, y se niega a existir con otro.
- **Una medida que falta** deja su número en la media y pone su máscara a 1. También apaga `net_last`, aunque el simulador sepa cuánto fue.
- **Sin límite de potencia**, el margen sería infinito. Se queda en el percentil 99,9 de los que se vieron: tener más sitio no cambia qué conviene hacer.
- `outside` dice qué parte de los números se sale del rango visto. Admite 0,05 de más por cada lado, para que un año de desgaste no parezca una batería nueva.
- Un contador que repite una lectura vieja no se puede rehacer desde un estado guardado, porque lo que marca depende de lo que hizo el control antes. La tabla rechaza un banco que los tenga. Al decidir sí se pueden ver.

### Variantes

Son ajustes de `ObservationSettings`, para comparar qué aporta cada parte:

| Ajuste | Qué cambia | Números |
|---|---|---|
| `forecast: false` | Quita la demanda y el sol que se esperan | 43 |
| `community: false` | Quita `community_room`, `community_net_last` y `community_meter_lost` | 54 |
| `history: true` | Añade la demanda y el sol de las últimas 24 horas, una a una (`load_24_hours_ago` … `sun_1_hours_ago`) | 105 |
| `normalize: false` | Deja los números como salen de la escala fija | 57 |

## Qué puede decir la política

Un número entre −1 y 1 por equipo. Lo que se salga cuenta como el extremo, y se guarda tal como se propuso. Con $P$ la potencia nominal de la batería y $u$ su número, `form` elige qué manda:

| `form` | Suelo | Techo | |
|---|---|---|---|
| `floor` | $Pu$ | $P$ | La forma normal, por la [quinta decisión](decisiones/0005-la-bateria-recibe-un-suelo.md). Con $u=-1$ es el autoconsumo |
| `band` | $Pu$ | del suelo a $P$, según un segundo número | Con el segundo en 1 es `floor`; con −1, `power` |
| `power` | $Pu$ | $Pu$ | Una potencia fija, marque lo que marque el contador |
| `residual` | el de una regla más $2Pu$ | el de la regla, o el suelo si es mayor | Con cero es exactamente la regla |

Un coche o un aparato recibe siempre una potencia: de cero, o de lo que pueda devolver, a la de su cargador. Un cargador no hace nada por debajo de su mínimo, así que lo que cae entre cero y ese mínimo va al más cercano de los dos. Con `residual`, el número mueve la potencia de la regla hasta el recorrido entero.

`encode` hace el camino contrario: da los números que habrían dado una orden, o los más parecidos que esa forma puede decir. Con él se aprende de lo que hicieron otros controles.

## Las ventanas

`WindowEnv` mueve muchas comunidades a la vez. Cada una recorre un trozo de siete días de un escenario y, al acabar, empieza otro en otro sitio:

- El escenario y la hora de comienzo se sortean. Una ventana nunca junta dos escenarios.
- La batería empieza con cualquier energía entre su reserva y el total, y el pico, con el que llevaría el autoconsumo a esa altura del mes.
- La primera ventana de cada comunidad se corta en un punto al azar. Si no, todas empezarían las siguientes a la vez.
- **El final de una ventana no es el final del problema.** `cut` avisa de que ha acabado y `after` guarda el estado que dejó la física, para que quien aprende siga sumando el valor de lo que viene.
- Cuando una comunidad empieza otra, solo ella olvida: la regla de debajo, el filtro y la reserva de las demás siguen como estaban.
- Cada comunidad sortea con su propio generador, que depende de la semilla de su red y de su puesto. Una red recorre lo mismo sola o acompañada, y dos algoritmos con la misma semilla ven los mismos escenarios.
- `focus` elige de qué grupos de escenarios salen las ventanas siguientes. Es lo que usa un currículo.

**La recompensa se divide entre una escala por escenario**, para que una tarifa cara no pese más que una barata. Es lo que paga una casa por hora con el autoconsumo, y no baja de la décima parte de la mediana del banco: sin ese mínimo, la recompensa de una casa que casi no paga sería enorme. La escala está en `env.reference.scale`. El gasto de los presupuestos no se divide: va en kWh.

`HomesVectorEnv` enseña lo mismo como un entorno vectorial de [Gymnasium](https://gymnasium.farama.org/) 1.4, con cada vivienda como un entorno. Usa el modo `SAME_STEP`: cuando una ventana acaba, la observación que devuelve ya es la de la siguiente, y la última de la anterior va en `info["final_obs"]`. `terminated` siempre es falso. Sirve para que un agente escrito por otros aprenda en las mismas condiciones.

## Los registros

`ParquetStore` guarda lo que hizo un control en un archivo Parquet, con una fila por vivienda y hora. Lleva el estado, la orden, lo pedido, lo ejecutado, lo que pasó, la recompensa por partes, los presupuestos y quién decidió: los números que propuso, con qué forma y con qué densidad de probabilidad. No lleva la observación, porque se rehace.

- Cualquier programa que lea Parquet lo abre. Las columnas se llaman como los campos del código: `flows.net_kw`, `flows.unit_kw.car`, `reward.energy`, `cost.service_kwh`.
- La cabecera dice la versión del formato, el banco con su huella, la forma de la acción y la huella de los números. `read_header` la lee sin cargar lo demás.
- Al leer se vuelve a calcular la huella. Un archivo cortado o con un número cambiado da un error, y uno de otra versión, también.
- El nombre sale del control y de la huella, así que los mismos episodios dan siempre el mismo nombre. El tiempo que tardó en decidir se guarda, pero no cuenta para la huella.

## El juez

`CityLearnSimulator` mueve las mismas comunidades con [CityLearn](https://github.com/intelligent-environments-lab/CityLearn) 3.10.3. Se cambia por el nuestro sin tocar nada más:

```python
import numpy as np

from energypilot.judge.simulator import CityLearnSimulator
from energypilot.safety.boxes import Boxes
from energypilot.simulation.episode import run_episodes

rule = Choice(name="self-consumption").make("energypilot.controllers")
judged = run_episodes(CityLearnSimulator(bank, Persistence(bank), 1), rule, Boxes(), scenarios=np.array([0]))
print(judged.flows.net_kw.shape)
```

De CityLearn salen la potencia que circula, la energía que se guarda, el desgaste y lo que marca el contador. La vista, el seguimiento del contador, los límites y las cuentas son el mismo código en los dos, porque CityLearn no los tiene o los calcula de otra manera.

Tres cosas se hacen a propósito:

- **Toda llegada dice con cuánta energía viene el coche**, y es una sesión nueva. Si no, CityLearn sigue con el valor de la visita anterior.
- **Los cortes de luz se aplican después de su fila**, como en el núcleo. Su modelo de corte no se usa, porque también decide por la batería.
- **Con `home_limits=True`, CityLearn recorta lo que una casa toma por encima de su límite.** Hace de testigo: si la capa de seguridad ya lo evita, no tiene nada que recortar.

### Cuánto se parecen

Las pruebas mandan a los dos las mismas potencias al azar, también más de lo que puede un equipo y menos de lo que necesita un cargador, y comparan cada fila. Pasan por una batería llena y otra vacía, un coche que llega justo detrás de otro, uno que llega casi lleno y una casa en el límite de su conexión. Con cada cambio se juegan 216 horas y 288 cuartos de hora. El año entero se pide aparte:

```bash
uv run --no-sync pytest -m slow -o log_cli=true --log-cli-level=INFO tests/judge/test_parity.py
```

| La mayor diferencia en una fila | Se admite | En 8.712 horas |
|---|---|---|
| Casas con batería | 10⁻⁵ kWh | 3,5·10⁻⁶ kWh |
| Casas con batería, coche y aparato | 5·10⁻⁵ kWh | 7,6·10⁻⁶ kWh |
| Factura del año | 0,01 % | 8·10⁻⁹ % |

CityLearn guarda sus series con unas siete cifras, y de ahí salen diferencias de ese tamaño.

## Cuánto tarda

| | Comunidades a la vez | ms en mover todas una fila | Filas de comunidad por segundo | GHz |
|---|---|---|---|---|
| El entorno | 240 | 14,1 | 17.051 | 1,29 |
| El entorno y la observación | 240 | 16,6 | 14.487 | 1,21 |
| El entorno | 480 | 20,7 | 23.239 | 1,34 |
| El entorno y la observación | 480 | 24,4 | 19.681 | 1,35 |
| El núcleo, al evaluar | 1 | 1,9 | 526 | 1,37 |
| CityLearn, al evaluar | 1 | 10,5 | 96 | 1,36 |

Cada comunidad tiene cuatro viviendas y cada fila es una hora. Es tiempo de procesador en un hilo de un AMD Ryzen 9 8945HS limitado a 10 W, con otros programas en marcha, y al lado va la frecuencia media del reloj mientras se medía. Con el reloj más rápido saldrían cifras mejores: estas sirven para compararse entre ellas. Se repiten con:

```bash
uv run --no-sync python -m tests.environment.measure_speed
```

CityLearn solo, con las 17 viviendas de sus datos de 2022 y sin nada de este proyecto, tarda 12,4 ms por hora simulada, y 30,4 con sus ocho cargadores. Son 400 horas a 1,4 GHz, con el efecto de los demás programas descontado.
