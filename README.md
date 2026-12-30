# EnergyPilot

EnergyPilot compara formas de gestionar la energía de una comunidad de viviendas con placas solares, baterías y coches eléctricos. Enfrenta los controles de siempre con agentes que aprenden por prueba y error, y mide cuándo compensa usar cada uno sin saltarse los límites de seguridad. Todo ocurre en un simulador.

## Estado

El proyecto está empezando. Hoy funciona esto:

- un simulador que mueve muchas comunidades a la vez y calcula las baterías con las ecuaciones de [CityLearn](https://github.com/intelligent-environments-lab/CityLearn) 3.10.3;
- una comunidad inventada, igual en cualquier ordenador, para probar sin descargar datos;
- cuatro controles: dos reglas sencillas, una regla que se puede ajustar y un control predictivo, que cada hora planifica las 24 siguientes;
- dos pronósticos: repetir el día anterior y conocer el futuro, que solo sirve para comparar;
- tres formas de calcular un plan conociendo el futuro, para saber cuánto queda por ganar;
- la cuenta de lo que cuesta cada control y de cuánto servicio deja sin dar;
- las órdenes `demo`, `evaluate` y `components`.

Faltan los datos de viviendas reales, el filtro que hace cumplir los límites de cada casa y de la comunidad, los agentes y los informes. **Todavía no hay resultados**: los números de esta página salen de la comunidad inventada y solo enseñan cómo se usa el programa. Las preguntas del estudio y lo que haría rechazar cada hipótesis están en [docs/hipotesis.md](docs/hipotesis.md), escritos antes de entrenar los agentes del estudio. Allí se dice también que las cuatro viviendas reservadas para la prueba final se usaron antes en un ensayo, y que ninguno de sus números se publica.

## Probarlo

Hacen falta Linux, Git y [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.9.30 o posterior, que instala la versión de Python que toca y las dependencias: unos 280 MB de descarga, que ocupan 860 MB en el disco. No hace falta GPU.

```bash
git clone https://github.com/GonxKZ/energypilot-safe-deep-reinforcement-learning.git
cd energypilot-safe-deep-reinforcement-learning
```

La demostración compara las dos reglas durante una semana en cuatro comunidades inventadas. La primera vez tarda más que las siguientes, porque compila la física y la guarda:

```console
$ uv run energypilot demo
synthetic: 4 scenarios of 7 days, 4 homes each
forecast persistence; safety layer boxes; seed 0

                           cost  service_kwh  request_kwh
idle                      69.72         0.00        20.31
self-consumption          49.90         0.00         0.18

Means per home and week:
  cost         energy, wear and peak, less what the battery keeps, in no currency
  service_kwh  energy that cars, appliances and homes missed
  request_kwh  energy asked for above the limits of the connection
```

`idle` no usa la batería y carga el coche a toda potencia en cuanto llega. `self-consumption` guarda en la batería el sol que sobra, lo gasta después y reparte la carga del coche hasta la hora de salida. Las columnas son medias por vivienda y semana:

- `cost`: la energía comprada menos la vendida, el desgaste de la batería y el pico de potencia, descontando lo que queda guardado. Es dinero sin moneda, porque la tarifa también es inventada;
- `service_kwh`: la energía que les faltó a los coches y a los aparatos al desenchufarse, o a la casa en un corte;
- `request_kwh`: la energía que el control pidió por encima de los límites de la conexión. Aquí nadie se lo impide todavía, porque `boxes` solo hace cumplir los límites de cada equipo.

## Comparar otros controles

`evaluate` lee un archivo YAML con el escenario, los controles y la capa de seguridad. Este compara cargar el coche a toda potencia cuando llega (`flat-out`) con repartir la carga hasta que se va, que es lo que hace `self-consumption` si no se le dice otra cosa:

```console
$ uv run energypilot evaluate --config configs/evaluation/charging.yaml
synthetic: 12 scenarios of 28 days, 4 homes each
forecast persistence; safety layer boxes; seed 0

                                             cost  service_kwh  request_kwh
idle                                        72.89         0.00        25.34
self-consumption (charge=flat-out)          65.40         0.00        15.83
self-consumption                            50.88         0.00         0.13
```

Y este enfrenta a los controles que un agente tendrá que ganar:

```console
$ uv run energypilot evaluate --config configs/evaluation/reference-controls.yaml
synthetic: 4 scenarios of 7 days, 4 homes each
forecast persistence; safety layer boxes; seed 0

                           cost  service_kwh  request_kwh
idle                      69.72         0.00        20.31
self-consumption          49.90         0.00         0.18
tuned-rule                43.09         0.00         4.24
mpc                       40.86         0.00         0.17
best-plan *               38.63         0.00         0.00
```

- `tuned-rule` guarda la batería si en las próximas 24 horas viene un precio al menos un 25 % más alto. Carga los coches en las horas más baratas de su estancia y procura que la casa no pase de 4,5 kW.
- `mpc` es el control predictivo. En cada hora busca el plan más barato para las 24 siguientes con lo que diga el pronóstico, cumple la primera y vuelve a planificar. Su [guía](docs/control-predictivo.md) dice qué simplifica.
- `best-plan` lleva un asterisco porque conoce el futuro, y eso no puede hacerlo ninguna casa. Es el plan más barato que sabemos calcular y sirve de meta: lo que separa a los demás de él es lo que se puede ganar con un pronóstico o unas decisiones mejores.

Para probar otra cosa, copia [uno de esos archivos](configs/evaluation/charging.yaml) y cámbialo. `uv run energypilot components` dice qué se puede escribir en él y con qué ajustes. Si una clave está mal, el programa lo dice antes de empezar, con la ruta de la clave, y termina con el código 2.

Cada evaluación deja una carpeta en `runs/`, o donde digan `--output` o la variable `ENERGYPILOT_RUNS`. Dentro están la configuración completa, el coste por escenario y lo que hace falta para repetirla: la orden, el commit, las semillas, las versiones y la máquina. Si el código tenía cambios sin confirmar en Git, también queda escrito.

## En un contenedor

La imagen ejecuta la demostración sin red, con un usuario sin privilegios:

```bash
docker build --tag energypilot .
docker run --rm --network none --memory 1g energypilot
```

## Cómo está organizado

![Las órdenes leen una configuración, que comprueba los nombres en el registro. El registro descubre escenarios, pronósticos, controles y capas de seguridad. Las órdenes los juegan en el simulador, ponen precio a lo que pasa y guardan la ejecución.](docs/diagramas/modulos.svg)

Cada caja es una carpeta o un archivo de `src/energypilot`. Una flecha continua es una importación. Las discontinuas son las carpetas que `registry` lee para encontrar componentes: añadir un control es añadir un archivo, sin apuntarlo en ninguna lista. Las piezas de la derecha no se conocen entre sí. Se hablan con los tipos de `contracts`, que no depende de nadie, y por eso cada una se puede cambiar o probar sola.

En el dibujo no salen `oracles`, que calcula los planes con el futuro conocido, ni `networks`, que entrena muchas redes neuronales a la vez y que todavía no usa ninguna orden.

- [Formulación](docs/formulacion.md): qué ve un control, qué puede pedir, cómo responde la física y cómo se calcula la recompensa.
- [Hipótesis](docs/hipotesis.md): qué se quiere averiguar y qué haría rechazar cada una.
- [El control predictivo](docs/control-predictivo.md): el problema que resuelve, qué deja fuera y cuánto tarda.
- Decisiones: [simulador propio con CityLearn de juez](docs/decisiones/0001-simulador-propio.md), [componentes que se descubren](docs/decisiones/0002-componentes-descubiertos.md), [el filtro mide, la política no](docs/decisiones/0003-el-filtro-mide.md) y [un problema lineal con HiGHS](docs/decisiones/0007-problema-lineal-con-highs.md).
- [Cómo contribuir](CONTRIBUTING.md), [seguridad](SECURITY.md) y [cambios](CHANGELOG.md).

## Qué queda fuera

EnergyPilot no se conecta a ninguna instalación ni habla con contadores, cargadores o inversores. Tampoco simula el confort térmico, los límites de cada fase, la tensión y los flujos de la red, el envejecimiento de una batería por el paso del tiempo ni las emisiones marginales. Un electrodoméstico se trata como si se pudiera parar a medias, aunque muchos no se pueden.

El simulador supone que nadie cambia sus costumbres por el control, que la comunidad no mueve el precio y que las casas se comunican en segundos.

## Licencia

El código se publica con licencia [MIT](LICENSE). Los datos y los modelos de terceros conservan la suya y no se incluyen en el repositorio.
