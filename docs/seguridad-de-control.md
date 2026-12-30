# Seguridad del control

Un control pide potencias. Entre él y los equipos hay siempre una **capa de seguridad**, que dice cuáles se ejecutan. Nada de lo que hace esa capa se aprende, así que lo que garantiza vale igual para una regla, para un agente bien entrenado y para uno que acaba de empezar.

Aquí se cuenta qué capas hay, qué cede cuando no cabe todo, cuándo pierde el mando un control y qué queda sin garantizar. Los límites y los presupuestos están definidos en la [formulación](formulacion.md). La [sexta decisión](decisiones/0006-proyeccion-exacta.md) explica por qué se hizo así.

## Qué capas hay

| Capa | Qué hace | Archivo |
|---|---|---|
| `boxes` | Recorta cada equipo a lo que puede dar o tomar. Lo que se pasan la casa y la comunidad solo lo mide | |
| `projection` | Ejecuta la potencia más cercana a la pedida que cabe en los equipos, en las casas y en la comunidad | [`projection.yaml`](../configs/safety/projection.yaml) |
| `projection` con `deadline` | Lo mismo, y además ningún aparato baja de la potencia mínima con la que aún llega a tiempo | [`deadline.yaml`](../configs/safety/deadline.yaml) |
| `shield` | Proyecta, vigila al control y da el mando a otro cuando deja de fiarse de él | [`shield.yaml`](../configs/safety/shield.yaml) |

La capa se elige en el archivo de la evaluación, copiando lo que pone en el de la tabla:

```yaml
safety: { name: shield, settings: { most_distance_kw: 2.0 } }
fallback: { name: self-consumption, settings: { charge: flat-out } }
```

## La proyección

La **proyección** cambia lo pedido lo menos posible. Si se piden las potencias $p_i$, busca las $a_i$ que caben y quedan más cerca:

```math
\min_a\ \sum_i(a_i-p_i)^2\quad\text{con}\quad l_i\le a_i\le u_i,\quad \underline S_b\le\sum_{i\in b}a_i\le\overline S_b,\quad \underline S\le\sum_i a_i\le\overline S
```

Los límites son los de cada equipo $i$, los de cada casa $b$ y los de la comunidad, con la demanda y el sol de la fila ya restados. La [formulación](formulacion.md#límites) da los nombres que tienen en el código. Lo pedido es `requested_kw`, y lo ejecutado, `power_kw`. La solución siempre tiene esta forma:

```math
a_i=\min\{\max(p_i-\nu-\mu_b,\ l_i),\ u_i\}
```

A todos los equipos se les quita lo mismo, $\nu$, hasta que la comunidad cabe. A los de una casa que está en su propio límite se les quita además $\mu_b$. Cada uno se para en su extremo. Cuando sobra sol, esas cantidades son negativas y la potencia sube. En `safety/_nearest.py`, $\nu$ se llama `common`, y lo que se quita en total en una casa, `cut`.

Esa forma sale de las condiciones de Karush, Kuhn y Tucker. En un problema como este, solo las cumple la mejor solución ([Boyd y Vandenberghe](https://web.stanford.edu/~boyd/cvxbook/), apartado 5.5.3).

Un ejemplo con dos casas y dos equipos en cada una, que van de −3 a 5 kW. La primera pide 5 y 4 kW; la segunda, 6 y −1. Cada casa puede tomar 6 kW, y las dos juntas, 8,5. Sale $\nu=1{,}25$ para todos y $\mu_1=0{,}25$ para la primera casa:

| | Pide | Se ejecuta | Suma |
|---|---|---|---|
| Primera casa | 5 y 4 | 3,5 y 2,5 | 6 |
| Segunda casa | 6 y −1 | 4,75 y −2,25 | 2,5 |

El último equipo estaba dando energía, y ahora da más: también así se deja sitio.

### Si no cabe todo

Hay tres clases de límites, y ceden en este orden:

1. **El plazo de los aparatos**, que solo cuenta con `deadline: true`. Se cumple primero todo lo que cabe, y se renuncia al resto. Un coche que necesita 7 kW en una casa con 5 libres recibe los 5, aunque el control no pidiera nada para él.
2. **La conexión.** Cuando la demanda se pasa ella sola, la batería da lo que tiene y los aparatos se paran. Lo que siga sobrando se apunta en `residual_kw`.
3. **El equipo no cede nunca.** Nadie recibe una orden que no pueda cumplir.

### Cargadores que no arrancan con poco

El cargador de un coche necesita al menos `least_kw`, unos 1,4 kW. Con menos no circula nada. Si al repartir le queda una potencia más baja, se para y su sitio pasa a los demás. Con 2 kW libres y dos coches que piden 7, uno carga a 2 kW y el otro espera.

Se paran de uno en uno, empezando por el que menos tiene. Solo hay una excepción: si las casas tienen que consumir para no verter de más, el cargador toma su mínimo en vez de pararse.

### Peticiones que no tienen sentido

Lo que no es un número no pide nada, y un infinito pide todo lo que se pueda. Si dos límites se contradicen, manda el de arriba y el exceso queda en `residual_kw`. Siempre hay respuesta, y siempre es un número.

## El escudo

La proyección corrige cada petición, pero no se pregunta si el control ha perdido el rumbo. De eso se encarga el **escudo**. Tiene preparada una **reserva**, que es otro control, sencillo y conocido: aquí, la regla que carga los coches en cuanto llegan.

![Quién decide cada fila con el escudo puesto](diagramas/filtro-y-escudo.svg)

La reserva decide la fila si se da alguno de estos cuatro motivos:

- la orden trae un valor infinito o que no es un número;
- el control avisa de que ve algo para lo que no está preparado (`trusted`);
- lo que cabe queda demasiado lejos de lo pedido;
- se ha gastado un presupuesto de servicio más deprisa de lo que pasa la semana.

El control recupera el mando en la primera fila sin motivos. Lo que pide la reserva también se proyecta.

### Qué se vigila

| Señal | Suena si | Efecto | Ajuste |
|---|---|---|---|
| `residual` | la fila se pasa de la conexión en más de 1 W | `count` | |
| `deadline` | no cabe lo que los aparatos necesitan para llegar a tiempo | `count` | `deadline` |
| `order` | algún valor de la orden no es finito | `fallback` | |
| `observation` | el control no se fía de lo que ve | `fallback` | |
| `distance` | lo que cabe está a más de 2 kW de lo pedido | `fallback` | `most_distance_kw` |
| `service_kwh` | la parte gastada de ese presupuesto es mayor que la parte de la semana que ha pasado | `fallback` | `budgets` |
| `request_kwh` | lo mismo, con el otro presupuesto | `fallback` | `budgets` |
| `interventions` | en un día se corrige más del triple de filas que en validación | `warn` | `usual_interventions` |
| `equipment` | una batería se aparta de lo mandado en más del 1 % de su potencia nominal | `warn` | |
| `decision_ms` | el control tarda demasiado en decidir | `warn` | `most_decision_ms` |

- `count` deja una alarma en cada fila en la que pasa. `warn` avisa y `fallback` da el mando a la reserva, y los dos dejan una sola alarma, cuando empiezan.
- Cada alarma dice la copia, la fila, el valor y el umbral. Se leen en `alarms`. Al empezar otro episodio, cada copia olvida las suyas y no toca las de las demás.
- Una fila que se pasa de la conexión se guarda además entera en `breaches`: lo que se veía, lo que se pidió, los límites y lo que se ejecutó. Con eso se puede repetir la decisión. Se guardan las 1.000 últimas.
- La distancia se mide en la comunidad entera, como la raíz de la suma de los cuadrados. Tres casas a las que les faltan 1,2 kW están a 2,08.
- Con `deadline`, un control que deja los coches para el final pierde el mando: cuando ya no queda más remedio que cargarlos, lo que cabe está lejos de lo que pide.
- La cuenta de los presupuestos empieza de cero cada semana, porque son por casa y semana. Un gasto grande el lunes puede dejar el mando a la reserva varios días.

### Qué falta por medir

`shield.yaml` lleva 2 kW de distancia como punto de partida. Los presupuestos y la tasa normal de intervenciones salen del estudio, que aún no se ha hecho. Mientras valgan `null`, nadie vigila esas señales. Se ha preferido así: un número inventado parecería un resultado.

La parte de las horas en que mandó la reserva hay que publicarla con cada resultado. Si es alta, el mérito es de la reserva.

## Qué garantiza

En la fila que se decide, y para cualquier petición:

- **Cada equipo recibe una potencia que puede cumplir.** No hay excepciones.
- **Las casas y la comunidad no pasan de su límite sin que se sepa.** Si se pasan, `residual_kw` es mayor que cero y dice cuánto. Al comprar, eso solo ocurre cuando no se cabe ni con los aparatos parados y la batería dando todo lo que puede. Al verter hay otro caso, que se cuenta en [lo que no garantiza](#qué-no-garantiza).
- **Lo que se manda circula.** Ningún cargador se queda con una potencia a la que no arranca.
- **Siempre hay respuesta.** La búsqueda tiene un tope de vueltas, y suelen bastarle tres.

### Con qué supuestos

- La capa conoce la demanda y el sol medios de la fila, como los conocen un inversor y un cargador que miden y corrigen en segundos. El control no los ve. Lo explica la [tercera decisión](decisiones/0003-el-filtro-mide.md).
- Los límites de cada equipo son los de verdad. En el simulador salen de la misma ecuación que mueve la batería. En una casa pueden fallar, y para eso está la señal `equipment`.
- Las casas se comunican entre sí. Sin eso no se puede repartir un límite común.

### Qué no garantiza

- **Las filas siguientes.** Cada fila se decide sola. Si tres coches comparten una conexión y nadie los adelanta, puede llegar una hora en la que ya no quepan los tres. `deadline` mira lo que necesita cada coche, no lo que van a competir después.
- **Los picos dentro de la fila.** Se limita la potencia media.
- **El servicio.** Que un coche salga cargado depende del control. Los presupuestos vigilan cuánto falta, y el escudo actúa cuando ya ha faltado algo.
- **Que la decisión sea buena.** Un control disparatado acaba ejecutando potencias admisibles y caras.
- **La mejor elección de cargadores.** Decidir cuáles arrancan es un problema de combinaciones, y aquí se resuelve con una regla. Al límite de compra le da igual, porque un cargador parado nunca se pasa de él. Si las casas tienen que consumir para no verter de más, puede quedar un exceso que otra elección habría evitado.

## Cuánto tarda

Filtrar una fila cuesta menos que simularla. Esto tardan 960 comunidades de cuatro casas, todas a la vez y en milisegundos de procesador:

| | Nadie pide nada | Se pide todo a la vez, con todos los plazos encima |
|---|---|---|
| `projection` | 0,6 | 0,9 |
| `projection` con `deadline` | 0,5 | 1,2 |
| `shield` con plazos, presupuestos e intervenciones | 1,3 | 4,3 |
| La misma fila en el simulador, con `boxes` | 4,1 | 6,0 |

Se midió el 30 de diciembre de 2026 en una máquina de GitHub (AMD EPYC 9V74), con un solo hilo. Esta orden lo repite en la tuya, también con 60 comunidades y con 480:

```bash
uv run --no-sync python -m tests.safety.measure_times
```

## El precio de los presupuestos

Los límites de una fila se imponen. Los presupuestos de servicio no se pueden imponer así, porque se gastan a lo largo de una semana: hay que aprender a cumplirlos. Para eso cada uno tiene un **multiplicador**, que es el precio que paga el agente por cada kWh gastado. `Multipliers` lo sube cuando se gasta de más y lo baja cuando sobra:

```text
exceso     = (gasto medio por ventana − presupuesto) / máx(presupuesto, floor_kwh)
acumulado  = acumulado + exceso, entre 0 y most_accumulated
precio     = proportional · exceso + integral · acumulado + derivative · (lo que ha subido el exceso)
```

El precio nunca baja de cero. Solo con el término acumulado, que es la manera clásica, el gasto oscila alrededor del presupuesto; el proporcional lo amortigua ([Stooke, Achiam y Abbeel, 2020](https://arxiv.org/abs/2007.03964)). Cada red y cada presupuesto llevan su cuenta. `state` la da y `load_state` la recupera, para que un entrenamiento cortado siga por donde iba.

Es parte del aprendizaje y no garantiza nada: lleva el gasto medio hacia el presupuesto, y no dice qué pasa en una semana concreta.
