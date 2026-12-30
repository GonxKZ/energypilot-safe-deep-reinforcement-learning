# Formulación

Este documento explica qué problema resuelve un control: qué ve, qué puede pedir, cómo responde la comunidad y cómo se mide lo que consigue. Los nombres escritos como `net_kw` son los del código. La última sección dice qué falta por programar.

Una **comunidad** son varias viviendas que comparten un límite de potencia con la red. Cada una tiene placas solares, una batería y dos aparatos que pueden esperar: un coche y un electrodoméstico. El tiempo avanza por **filas** de $\Delta$ horas (`step_hours`), y todas las potencias son la media de su fila: positivas si entra energía en la casa o en el equipo, y negativas si sale. En cada fila, el control decide cuánta potencia toma o devuelve cada equipo.

## Estado y entradas

El estado se parte en dos: $x_t$ es lo que el control mueve y $\xi_t$, lo que le viene dado.

```math
x_{t+1}=f(x_t,a_t,\xi_t),\qquad \xi_{t+1}\sim P(\cdot\mid\xi_{\le t})
```

| | Qué es | Nombre | ¿Lo ve el control al decidir la fila $t$? |
|---|---|---|---|
| $x_t$ | energía de la batería y capacidad que le queda | `battery_kwh`, `battery_full_kwh` | Sí |
| $x_t$ | energía de cada aparato | `device_kwh` | Sí |
| $x_t$ | potencia neta de la fila anterior y pico del periodo de facturación | `net_kw`, `peak_kw` | Sí |
| $\xi_t$ | hora y fecha | `hour_of_day`, `day_of_week`, `day_of_year` | Sí |
| $\xi_t$ | precio de compra y de venta | `buy`, `sell` | Sí, el de la fila y los ya publicados (`announced_rows`) |
| $\xi_t$ | aparato enchufado, energía que pide y filas que le quedan hasta la salida declarada | `plugged`, `target_kwh`, `declared_rows` | Sí |
| $\xi_t$ | límites de potencia de la casa y de la comunidad | `home_import_kw`, `community_import_kw` | Sí |
| $\xi_t$ | demanda, sol, temperatura y CO₂ | `load_kw`, `pv_kw`, `outdoor_c`, `co2_kg` | **Solo los de la fila anterior** |
| $\xi_t$ | cortes, llegadas y salidas que aún no han ocurrido | `grid_up`, `arrival_kwh`, `departs` | No |

El estado es un `CommunityState`. Las entradas salen de un `ScenarioBank`, que guarda muchos escenarios con sus series completas. Un control nunca recibe el banco: recibe una `View`, con los datos de la tabla que sí puede ver, y un pronóstico (`outlook`) de las filas que vienen.

En términos de aprendizaje, es un proceso de decisión que se observa a medias (POMDP), y lo oculto siempre viene de fuera: ninguna acción cambia la demanda ni el sol. De ahí salen tres consecuencias:

1. Recordar el pasado sirve para pronosticar, no para adivinar cómo está la batería. Por eso la observación lleva el pronóstico y no hacen falta redes con memoria.
2. Una serie grabada vale para cualquier control. Todos se comparan con las mismas series.
3. A cada recompensa se le resta lo que la casa habría pagado sin mover nada. Eso no depende de la acción, así que no cambia cuál es la mejor política, y quita ruido.

## Acción

Un control devuelve una `Order` para cada fila:

- **La batería recibe un suelo y un techo**, `battery_low_kw` y `battery_high_kw`. Entre los dos, el inversor sigue al contador de la casa para no comprar ni verter. Si $\ell_b$ es la demanda de la casa $b$, $g_b$ su sol y $p_{b,d}$ la potencia de cada aparato, sin la batería el contador marcaría $`n^{0}_b=\ell_b-g_b+\sum_d p_{b,d}`$. Con ella,

```math
p^{\text{bat}}_b=\min\{\max(-n^{0}_b,\ \texttt{battery\_low\_kw}),\ \texttt{battery\_high\_kw}\}
```

- **Cada aparato recibe una potencia**, `device_kw`.
- `trusted` vale falso si el control ve algo para lo que no está preparado. La capa de seguridad puede dar entonces el mando a otro.

Con el suelo en menos la potencia nominal y el techo en la nominal sale el autoconsumo de siempre (`self-consumption`). Con los dos iguales, una potencia fija. El suelo tiene una ventaja: el inversor corrige dentro de la fila lo que el pronóstico falló, y una potencia fija no.

Una política no escribe la orden: da un número $u$ entre −1 y 1 por equipo. El de la batería es su suelo, $Pu$, con el techo en $P$ ([quinta decisión](decisiones/0005-la-bateria-recibe-un-suelo.md)). El de cada aparato es su potencia. Hay otras tres formas de leer esos números, y están en [el documento del entorno](entorno.md#qué-puede-decir-la-política), con lo que ve la política.

`request` convierte la orden en lo que harían los equipos por su cuenta, si nadie vigilara los límites de la conexión:

- Un aparato toma o devuelve lo que puede: un coche casi lleno, solo lo que le cabe. Un cargador no arranca por debajo de su mínimo (`least_kw`). El $p_{b,d}$ de la fórmula es ya esa potencia, así que la batería no alimenta una carga que no existe.
- La batería sigue al contador hasta donde llega su energía. Si ofreciera más de la que tiene, taparía lo que el coche pide por encima del límite.
- Un suelo mayor que cero es una carga a propósito, y cuenta entera aunque no quepa. Solo la recorta la potencia nominal.
- Una orden que no es un número no mueve nada.

## Una fila

Todos los controles pasan por el mismo bucle, `run_episodes`, y cada fila por la misma función, `play_row`:

1. `view()` enseña lo que se sabe al empezar la fila.
2. `act` devuelve la orden.
3. `request` la convierte en potencias. Aquí entra ya la demanda real de la fila.
4. `rule` compara esas potencias con los límites y dice cuáles se ejecutan. El resultado es un `Ruling`.
5. `advance` mueve la física y devuelve lo que pasó, un `Flows`.
6. `observe` enseña la fila entera a la capa de seguridad.

El control decide sin saber la demanda ni el sol de la fila. La capa de seguridad sí los conoce, por la [tercera decisión](decisiones/0003-el-filtro-mide.md).

## Transición

La física está en `simulation/kernel.py`. Las baterías siguen las ecuaciones de CityLearn 3.10.3, y una prueba las compara con las suyas ([primera decisión](decisiones/0001-simulador-propio.md)).

**Batería.** Pierde primero su autodescarga (`self_discharge_per_hour`). Después, sea $e$ su energía, $C_0$ la capacidad de fábrica (`capacity_kwh`), $C$ la que le queda (`battery_full_kwh`) y $P$ su potencia nominal (`power_kw`). La energía $E$ que pasa por sus bornes al pedirle la potencia $p$ es

```math
\begin{aligned}
\text{al cargar:}\quad & E=\min\Big\{|p|\,\Delta,\ \ P\,c\!\left(\tfrac{e}{C_0}\right)\Delta,\ \ \tfrac{C-e}{\eta+k}\Big\}\\
\text{al descargar:}\quad & E=\min\Big\{|p|\,\Delta,\ \ P\,d\!\left(\tfrac{e}{C_0}\right)\Delta,\ \ \eta\,(e-e_{\min})\Big\}
\end{aligned}
```

- $c$ y $d$ son `charge_curve` y `discharge_curve`: la parte de la potencia que admite según lo llena que esté.
- $\eta$ es el rendimiento de un solo sentido, la raíz del de ida y vuelta: $\eta^2$ es `efficiency_scale` por `efficiency_curve`, que depende de la potencia media $E/\Delta$.
- $e_{\min}$ es la parte que no se usa: $C_0$ por uno menos `usable_fraction`.
- $k=\kappa C_0/(2C)$ es la capacidad que se pierde con cada kWh que pasa, y $\kappa$ es `capacity_loss`.

Como $\eta$ depende de $E$, la ecuación se resuelve repitiéndola. CityLearn da **dos vueltas justas**, y con otro número los resultados no coinciden. Al final, la batería guarda $e+\eta E$ si cargaba o $e-E/\eta$ si descargaba, y le quedan $C-kE$ de capacidad.

**Aparatos.** Uno enchufado que recibe una potencia $p$ guarda $\eta p\Delta$, con su rendimiento (`efficiency`) y sin pasar de su capacidad. Si puede devolver energía (`export_kw`), pierde $|p|\Delta/\eta$. Al llegar un coche, su energía es la que trae la sesión (`arrival_kwh`).

**Casa.** El contador marca $n_b=\ell_b-g_b+\sum_i a_{b,i}$ (`net_kw`), con $a$ la potencia que de verdad circuló (`unit_kw`). El pico $M_b$ (`peak_kw`) es el mayor $n_b$ del periodo de facturación, y vuelve a cero al empezar el siguiente (`period_rows_left`). Durante un corte, la casa no compra ni vende: lo que falte se apunta en `unserved_kwh`.

## Límites

`limits()` devuelve, para la fila que se decide, lo que cabe:

| Qué limita | Nombre |
|---|---|
| Cada equipo | `unit_low_kw`, `unit_high_kw` |
| Cada casa, con su demanda y su sol ya restados | `home_low_kw`, `home_high_kw` |
| La comunidad, igual | `community_low_kw`, `community_high_kw` |
| Lo mínimo para que un aparato llegue a tiempo | `deadline_low_kw` |

Los extremos de la batería se obtienen preguntando a la misma ecuación que la mueve: se pide la potencia nominal, se vuelve a pedir lo que ha salido, y así hasta cuatro veces. Cualquier potencia dentro de los límites de un equipo circula tal como se pide, con una excepción: un cargador que recibe una potencia entre cero y su mínimo se queda parado.

## Recompensa

Se mide en dinero, por casa y por fila. Con $F(n)=p^{+}\max(n,0)-p^{-}\max(-n,0)$, donde $p^{+}$ y $p^{-}$ son `buy` y `sell`, y con $[x]^{+}=\max(x,0)$:

```math
\begin{aligned}
r_b={}&\underbrace{\Delta\,[F(\ell_b-g_b)-F(n_b)]}_{\texttt{energy}}\;\underbrace{-\,c_w\,\Delta\,\Big(|a^{\text{bat}}_b|+\sum_d[-a_{b,d}]^{+}\Big)}_{\texttt{wear}}\\
&\underbrace{-\,w_p\,\sigma\,\big[\max(n_b,\underline M)-\max(M_b,\underline M)\big]^{+}}_{\texttt{peak}}\;\underbrace{-\,c_s\,(\text{falta}_b+\text{no servida}_b)}_{\texttt{service}}\\
&\underbrace{-\,w\,\Big\lVert \tfrac{p_b-a_b}{P_b}\Big\rVert^2}_{\texttt{correction}}\;\underbrace{-\,c_c\,\chi\,\Delta\,[\max(n_b,0)-\max(\ell_b-g_b,0)]}_{\texttt{carbon}}\;\underbrace{-\,c_r\,\Delta\,|n_b-n_b^{\text{ant}}|}_{\texttt{ramp}}
\end{aligned}
```

| Parte | Qué cuenta | Precio |
|---|---|---|
| `energy` | lo que se ahorra frente a la misma fila sin mover nada | la tarifa del banco |
| `wear` | cada kWh que entra o sale de la batería, y lo que un coche devuelve | `wear_price` ($c_w$), del banco; en la comunidad inventada, 0,06 por kWh |
| `peak` | lo que sube el pico del periodo por encima del mínimo que siempre se paga | `peak_price` ($w_p$), `peak_floor_kw` ($\underline M$) y `peak_share` ($\sigma$, la parte del mes que dura el periodo), del banco; en la comunidad inventada, 4,81 por kW y mes, con un mínimo de 2,5 kW |
| `service` | la energía que le faltó a un aparato al irse, o a la casa en un corte | `service_price` ($c_s$), 5 por kWh |
| `correction` | la distancia entre lo pedido ($p_b$) y lo ejecutado ($a_b$), en partes de la potencia nominal ($P_b$) | `correction_weight` ($w$), 0,1 |
| `carbon` | el CO₂ de lo que se compra de más o de menos, con $\chi$ los kg de cada kWh (`co2_kg`) | `carbon_price` ($c_c$), 0 por kg |
| `ramp` | lo que cambia el contador desde la fila anterior, en la que marcó $n_b^{\text{ant}}$ | `ramp_price` ($c_r$), 0 por kW y hora |

- Los cuatro últimos precios son ajustes de la recompensa (`RewardSettings`), y la tabla da el que tienen si nadie los cambia. Con un precio de cero, `carbon` y `ramp` no cuentan.
- El pico se cobra según sube. Las partes de un periodo suman el precio por lo que subió su pico, y cada fila paga lo suyo.
- Quien pide algo que se puede ejecutar no paga `correction`.
- Los precios del pico y del desgaste **están en el banco** y no en los ajustes de la recompensa. Así, la recompensa, las métricas y todos los controles cobran lo mismo, también con una tarifa que no cobra el pico.
- Los precios pueden ser negativos, porque los del mercado lo son algunas horas. Lo único que no se admite es vender más caro que comprar.
- Durante un corte no hay factura, ni para el control ni para la casa que no mueve nada.

`bill` suma lo que paga una casa en el escenario entero, sin comparar con nadie: energía, desgaste y pico. La energía que gana o pierde la batería entre el principio y el final se valora al precio medio, para que vaciarla no parezca un ahorro.

## Restricciones

```math
\max_\pi\ \mathbb E\Big[\sum_t\gamma^t r_t\Big]\quad\text{con}\quad a_t\in\mathcal A(x_t,\xi_t)\ \ \forall t\quad\text{y}\quad \mathbb E\Big[\sum_{t\in\text{ventana}}c_{i,t}\Big]\le d_i
```

Para aprender, cada escenario se parte en ventanas de siete días ([cómo empiezan y acaban](entorno.md#las-ventanas)). El final de una ventana no es el final del problema: se sigue sumando el valor del último estado. Para evaluar no hay ventanas ni descuento: se juega el escenario entero, y todos los controles empiezan con la misma energía (`start_kwh`).

Hay dos familias de restricciones:

- **Equipos y conexión**, $\mathcal A$: se cumplen en cada fila, y de eso se encarga la capa de seguridad.
- **Servicio**, $c_i$: dos presupuestos, por casa y semana, que calcula `ServiceBudgets`.

`service_kwh` es la energía que le falta a un aparato al irse más la que no se sirve en un corte. Solo cuenta lo que era posible dar: si un coche pide más de lo que cabe cargando a tope desde que llegó, la diferencia va a `impossible_kwh` y no se le carga a nadie.

`request_kwh` es lo que se pidió por encima de los límites de compra, antes de que actuara el filtro. Con $q_b$ lo que marcaría el contador si se ejecutara lo pedido, $L_b$ y $L$ los límites de la casa y de la comunidad y $m_b=\ell_b-g_b$ lo que marcaría sin mover nada:

```math
o_b=\big[q_b-\max(L_b,\,m_b)\big]^{+},\qquad s=\Big[\sum_b(q_b-o_b)-\max\big(L,\,\textstyle\sum_b m_b\big)\Big]^{+},\qquad c_b=\Delta\Big(o_b+\frac{s}{B}\Big)
```

Cada casa responde de su exceso $o_b$ y de una parte igual del que solo aparece al sumar las $B$ casas. Lo que la demanda se pasa por sí sola, sin ningún equipo en marcha, no cuenta.

Los valores de $d_i$ se fijarán con la regla que menos gasta de cada presupuesto, más un 10 %, antes de entrenar los agentes del estudio.

## Qué supone y qué falta

El modelo supone que la gente no cambia sus costumbres por el control y que la comunidad es demasiado pequeña para mover el precio. Si no fuera así, una serie grabada ya no valdría para cualquier control.

Todavía no están programadas estas partes, que son decisiones tomadas:

- **El filtro** que hace cumplir los límites de la casa y de la comunidad. Hoy, `boxes` solo hace cumplir los de cada equipo y dice en `residual_kw` cuánto se pasan los demás.
- **El descuento** con el que se aprende, $\gamma=e^{-\Delta/\tau}$ con $\tau=100$ h.
- **Las averías** de medidas y órdenes (`Faults`). Hoy, un banco que las trae da un error.
