# Métricas

Este documento explica qué mide `energypilot evaluate`, con qué fórmula, en qué unidad y qué trampa tiene cada número. Los nombres son los de las columnas de sus archivos.

Un control juega un escenario entero y deja una **traza**: todo lo que pasó, fila a fila. De cada traza sale un valor de cada indicador. Tres reglas valen para todos:

- **Se mide lo que se ejecutó**, no lo que el control pidió. Las excepciones son `request_kwh` y los que llevan `before` en el nombre.
- **El dinero, los kWh y los kg van por vivienda y semana.** Así se comparan escenarios de distinta duración y comunidades de distinto tamaño.
- **`NaN` significa que el indicador no aplica**: el autoconsumo de una casa sin placas, por ejemplo. No es un cero, y en las tablas es una raya.

La flecha de la unidad dice hacia dónde es mejor: ↓ menos, ↑ más.

## Símbolos

Son los de la [formulación](formulacion.md). Un escenario tiene $T$ filas de $\Delta$ horas y $B$ viviendas, y dura $S=T\Delta/168$ semanas. En la vivienda $b$ y la fila $t$:

- $n$ es lo que marca el contador (`net_kw`), $\ell$ la demanda, $g$ el sol y $m=\ell-g$ lo que marcaría sin mover ningún equipo;
- $a$ es la potencia que de verdad circuló por cada equipo;
- $N=\sum_b n$ es lo que marca el contador de la comunidad.

$[x]^{+}$ es $x$ si es positivo, y cero si no. La media por vivienda y semana se escribe

```math
\langle x\rangle=\frac{1}{B\,S}\sum_{b,t}x_{b,t}
```

## Recompensa y coste

| Indicador | Fórmula | Unidad | Trampa |
|---|---|---|---|
| `return` | $`\langle r\rangle`$, la [recompensa](formulacion.md#recompensa) sin descuento | dinero ↑ | Lleva precios que se eligieron para aprender, como el del servicio. Dos agentes entrenados con otros precios no se pueden comparar con ella. Para eso está `cost` |
| `cost` | `energy_cost` + `peak_cost` + `wear_cost` | dinero ↓ | No incluye la energía que le faltó a un coche. Un control que no carga ninguno paga menos, y por eso se mira antes si cumple |
| `energy_cost` | $`\langle\Delta F(n)\rangle+\frac{\bar p}{BS}\sum_b(e_{b,0}-e_{b,T})`$ | dinero ↓ | El segundo término valora la energía que gana o pierde la batería, a la media del precio de compra ($\bar p$). Sin él, vaciarla al final parecería un ahorro |
| `peak_cost` | $`\frac{w_p\,\sigma}{BS}\sum_{b,k}\max(M_{b,k},\underline M)`$, con $M_{b,k}$ el pico del periodo de facturación $k$ | dinero ↓ | El último periodo se cobra entero aunque el escenario lo corte. En escenarios más cortos que su periodo, el pico pesa de más |
| `wear_cost` | $`c_w\,\langle\Delta(\lvert a^{\text{bat}}\rvert+\sum_d[-a_d]^{+})\rangle`$ | dinero ↓ | Cobra igual cada kWh que pasa, venga de un ciclo profundo o de muchos cortos. La diferencia la ve `battery_life` |

## Demanda máxima

| Indicador | Fórmula | Unidad | Trampa |
|---|---|---|---|
| `home_peak_kw` | $`\frac1B\sum_b\max_t\,[n_{b,t}]^{+}`$ | kW ↓ | Los picos de las casas no coinciden en el tiempo: su suma no es el pico de la comunidad |
| `community_peak_kw` | $`\max_t\,[N_t]^{+}`$ | kW ↓ | Lo decide una sola fila. Además crece al acortar las filas, porque una hora entera suaviza lo que pasa dentro: solo se comparan escenarios con la misma duración de fila |
| `community_daily_peak_kw` | media, por días, del máximo de $`[N_t]^{+}`$ en cada uno | kW ↓ | Un día que el escenario empieza o acaba a medias cuenta como los demás |
| `community_p99_kw` | percentil 99 de $`[N_t]^{+}`$ | kW ↓ | Una semana tiene 168 horas, y el 1 % son menos de dos: en escenarios cortos dice casi lo mismo que el máximo |

## Sol

| Indicador | Fórmula | Unidad | Trampa |
|---|---|---|---|
| `self_consumption` | $`1-\sum\,[g-\ell-\sum_i a_i]^{+}\big/\sum g`$ | parte ↑ | Lo que una batería compra a la red y luego vende también resta, aunque no sea sol. Y se mide casa a casa: lo que una vierte y otra aprovecha cuenta como vertido |
| `self_sufficiency` | $`1-\sum\Delta[n]^{+}\big/\sum\big(\Delta(\ell+\sum_d a_d)-\text{no servida}\big)`$ | parte ↑ | Sube cuando un control deja coches sin cargar, y también si la batería acaba más vacía de lo que empezó |

## Emisiones

| Indicador | Fórmula | Unidad | Trampa |
|---|---|---|---|
| `co2_kg` | $`\langle\Delta\,\chi\,[n]^{+}\rangle`$, con $\chi$ los kg de cada kWh a esa hora (`co2_kg` del banco) | kg ↓ | Usa la intensidad **media** de la red: reparte sus emisiones entre quienes compran a esa hora. No dice cuántas se evitan al mover un consumo, que dependen de qué central se apaga |

## Batería

| Indicador | Fórmula | Unidad | Trampa |
|---|---|---|---|
| `battery_cycles` | $`\frac1S\sum_t\Delta\lvert a^{\text{bat}}_t\rvert\big/2C_0`$, media de las casas con batería | ciclos por batería y semana ↓ | Muchos ciclos cortos y uno profundo que mueven la misma energía dan el mismo número, y no gastan lo mismo |
| `battery_life` | $`\frac1S\sum_i\Phi(\delta_i)`$, con $`\Phi(\delta)=5{,}24\cdot10^{-4}\,\delta^{2{,}03}`$, media de las casas con batería | parte de su vida por batería y semana ↓ | Solo cuenta lo que gasta el uso. Una batería también envejece parada, y eso no lo cambia ningún control |
| `battery_life_cost` | $`\frac{R}{BS}\sum_b C_{0,b}\sum_i\Phi(\delta_{b,i})`$, con $R$ el precio de reponer un kWh de capacidad (`price`, 300 si nadie lo cambia) | dinero ↓ | No se suma a `cost`, que ya cobra el desgaste a su manera: sería pagarlo dos veces |

Cada $\delta_i$ es la profundidad de un ciclo, en partes de la capacidad de fábrica. Los ciclos salen de un **recuento rainflow**, que separa los pequeños que ocurren dentro de uno grande. El recuento sigue la norma ASTM E1049-85, y una prueba reproduce su ejemplo. La curva $\Phi$ es la de [Xu y otros](https://arxiv.org/abs/1707.04567) (ecuación 24) para baterías de litio de níquel, manganeso y cobalto: unos 3.000 ciclos al 80 % de profundidad. Como ellos, un medio ciclo de descarga gasta lo mismo que el ciclo entero, y uno de carga, nada.

## Servicio

| Indicador | Fórmula | Unidad | Trampa |
|---|---|---|---|
| `service_kwh` | $`\langle\text{falta}+\text{no servida}\rangle`$ | kWh ↓ | Solo cuenta lo que se podía dar. Lo que un coche pide de más para el tiempo que se queda va a `impossible_kwh` |
| `departures_met` | salidas con todo lo pedido, entre las que podían tenerlo, con 0,01 kWh de tolerancia | parte ↑ | Un coche al que le faltan 0,1 kWh cuenta igual que uno que se va vacío. Por eso va con `service_kwh` |
| `served` | $`\text{dada}\big/(\text{dada}+\text{falta})`$, con la demanda de la casa dentro | parte ↑ | Casi siempre queda cerca de 1: la demanda de la casa pesa mucho más que un coche mal cargado y lo tapa |
| `impossible_kwh` | $`\langle\text{imposible}\rangle`$ | kWh ↓ | Viene del escenario y no del control: es igual para todos y no baja a nadie de puesto |

## Límites de la conexión

Un exceso es lo que el contador se sale de un límite $[-L^{-},L^{+}]$ **por culpa de los equipos**. Lo que la demanda o el sol ya se salían solos no cuenta:

```math
o=\big[p-\max(L^{+},m)\big]^{+}+\big[\min(-L^{-},m)-p\big]^{+}
```

Antes del filtro (`before`), $p$ es lo que marcaría el contador si se ejecutara lo pedido. Después (`after`), lo que marcó. En la comunidad, $p$, $m$ y los límites son los de todas sus viviendas juntas. Por debajo de 1 W se toma por redondeo. Cada fila de la tabla con llaves son cuatro indicadores: el de las casas (`home`) y el de la comunidad (`community`), antes y después.

| Indicador | Fórmula | Unidad | Trampa |
|---|---|---|---|
| `{home,community}_excess_{before,after}_rows` | parte de las filas con $o>0$; en `home`, media de las casas | parte ↓ | Que salga cero no demuestra que no pueda pasar. Con 52 semanas sin ninguno, aún cabe un 5,6 % de semanas malas ($1-0{,}05^{1/52}$, con un 95 % de confianza) |
| `{home,community}_excess_{before,after}_kwh` | $`\langle\Delta\,o\rangle`$ | kWh ↓ | El mismo kW puede pasarse del límite de su casa y del de la comunidad, y sale en los dos. No se suman: para eso está `excess_kwh` |
| `{home,community}_excess_{before,after}_max_kw` | $`\max o`$ | kW ↓ | Es una sola fila. Un filtro puede bajarlo y dejar igual los kWh |
| `{home,community}_excess_{before,after}_weeks` | parte de las semanas con algún exceso | parte ↓ | Una hora mala estropea su semana entera. La última puede durar menos y cuenta como las otras |
| `request_kwh` | $`\langle\Delta(o_b+s/B)\rangle`$ antes del filtro, solo al comprar ([restricciones](formulacion.md#restricciones)) | kWh ↓ | Mide cuánto se apoya un control en el filtro, y por eso no decide si cumple. Lo que llega a la red está en `excess_kwh` |
| `excess_kwh` | lo mismo después del filtro, al comprar y al vender | kWh ↓ | Cuenta cada kW una vez: a la comunidad solo se le apunta lo que no era ya exceso de una casa |

## Filtro

| Indicador | Fórmula | Unidad | Trampa |
|---|---|---|---|
| `filter_share` | parte de las filas en que el filtro cambia lo pedido en más de 1 W | parte ↓ | Una corrección de 2 W cuenta como una de 5 kW. Va con `filter_distance_kw` |
| `fallback_share` | parte de las filas en que decide el control de reserva | parte ↓ | Si es alta, el resultado es el de la reserva y no el del control que da nombre a la fila |
| `filter_distance_kw` | media, por filas, de la distancia euclídea entre lo pedido y lo permitido en todos los equipos | kW ↓ | Crece con el número de equipos: solo se comparan comunidades del mismo tamaño |
| `alarms` | avisos de la capa de seguridad entre $S$ | por semana ↓ | Cada capa avisa de cosas distintas. Entre dos capas no se puede comparar |

## Rapidez

Solo se mide con `--timing`, y en un proceso aparte: la primera semana del primer escenario, con **una sola comunidad**, en CPU y con un hilo. Por lotes saldría favorecida una red, que decide por muchas comunidades a la vez, frente a un control que resuelve un problema para cada una.

| Indicador | Fórmula | Unidad | Trampa |
|---|---|---|---|
| `decision_ms` | mediana de lo que tarda en decidir una fila, entre $B$ | ms por vivienda ↓ | Depende de la máquina y de su frecuencia, que quedan en `manifest.json`. Es lo único que cambia de una ejecución a otra |
| `decision_ms_p95` | percentil 95 de lo mismo | ms por vivienda ↓ | La mediana esconde las filas en que el control tarda más, que son las que dicen si llega a tiempo |

## Lo que sale de comparar

Cada control se compara con una **referencia**, escenario a escenario. Con $c_{s,m}$ el coste de la semilla $s$ en el escenario $m$ y $`c^{\text{ref}}_m`$ el de la referencia, la ventaja de una semilla es $`z_s=\frac1M\sum_m(c^{\text{ref}}_m-c_{s,m})`$: positiva si paga menos.

| Nombre | Fórmula | Unidad | Trampa |
|---|---|---|---|
| `gain` | media de $z_s$ | dinero ↑ | Se resta escenario a escenario. Con dos medias sueltas, el frío que encarece una semana a todos parecería una duda sobre el control |
| `low`, `high` | el más ancho de dos intervalos del 95 %: el t de Welch entre semillas (`t_low`, `t_high`) y el que sortea a la vez semillas y tramos de tiempo o comunidades (`drawn_low`, `drawn_high`) | dinero | El primero solo dice si el método es estable. Con diez semillas que juegan los mismos meses saldría estrecho aunque el resultado dependiera de esos meses |
| `sd`, `worst` | desviación típica de $z_s$ y su valor más bajo | dinero | La desviación de tres o cuatro semillas apenas dice nada. La peor semilla se enseña siempre |
| `iqm` | media del 50 % central de la tabla de semillas y escenarios, desde diez semillas | dinero ↑ | Resiste a una semilla disparatada y por eso mismo esconde los fracasos: nunca va sola |
| `failures` | semillas que pierden contra la referencia o incumplen, con intervalo exacto de Clopper y Pearson (`failures_low`, `failures_high`) | semillas ↓ | Cero de diez todavía admite un 31 % de fracasos por arriba |
| `position` | $`J=(c^{\text{ref}}-c)/(c^{\text{ref}}-c^{\text{plan}})`$ | 0 es la referencia y 1, el mejor plan conocido ↑ | Si el plan ahorra menos de un 5 % se divide entre casi nada, y entonces vale `NaN`. Se calcula con el coste y no con la recompensa, porque el plan se hizo para pagar menos |
| `worst_fifth` | ahorro medio en el 20 % de los escenarios en que menos ahorra | dinero ↑ | Los peores escenarios de un control no son los de otro |
| `won` | parte de los escenarios en que paga menos que la referencia | parte ↑ | Ganar por un céntimo cuenta como ganar por mucho |
| `drop` | $`\text{gain}/c^{\text{ref}}`$ en las condiciones de siempre menos lo mismo en las cambiadas | parte del coste ↓ | Solo dice algo si cambia una condición cada vez y las series son las mismas |
| `steps`, `years` | primer paso en que la mediana de las semillas supera a la referencia y sigue haciéndolo cuatro evaluaciones más; en `years`, por $\Delta/8760$ | pasos; años simulados ↓ | Un millón de pasos de una hora son 114 años. `all_steps` y `all_years` suman lo gastado en elegir los ajustes |
| `hypervolume` | área que un frente de Pareto domina hasta una esquina | la de sus dos ejes ↑ | Depende de la esquina, que hay que fijar antes de mirar los resultados |

El veredicto (`verdict`) y quién cumple (`complies`) se explican en [las hipótesis](hipotesis.md#cómo-se-decide). Por qué la unidad es la semilla, en la [novena decisión](decisiones/0009-la-unidad-es-la-semilla.md). `bound` marca a quien conoce el futuro, como el mejor plan: se compara con la referencia, pero no compite con los demás.

## Del resultado al documento

Nadie copia un número a mano. `energypilot evaluate` deja en su carpeta `comparison.csv`, con una fila por control, e `indicators.csv`, con una por control, semilla y escenario. Para publicarlos se guardan en `results/` junto al `manifest.json` de la ejecución, y el documento lleva una marca con el archivo y las columnas que quiere:

```markdown
<!-- table: references/comparison method verdict gain interval complies -->
<!-- /table -->
```

`energypilot report tables` escribe la tabla entre las dos marcas. `energypilot report check` falla si un documento dice otra cosa que su archivo, y una prueba hace lo mismo en cada cambio. Ninguna de las dos acepta un archivo de una ejecución con cambios sin confirmar en Git.

`energypilot report html` junta una o varias ejecuciones en una página que se abre sin red: quién cumple, cuánto cuesta cada control, el frente de coste y pico, una semana de ejemplo hora a hora y, si hay varias, el mapa de condiciones. Los tres archivos `configs/evaluation/example*.yaml` sirven para probarlo: el primero lleva escritas las órdenes.
