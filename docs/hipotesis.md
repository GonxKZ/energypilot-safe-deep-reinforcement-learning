# Hipótesis

EnergyPilot quiere saber **cuándo gana cada clase de control, por cuánto y qué lo hace seguro**. Este documento dice qué se espera y qué resultado obligaría a rechazarlo. Se escribe antes de entrenar los agentes del estudio, y su fecha en Git lo demuestra. Si un umbral cambia después, los resultados tendrán que decirlo.

## Qué se compara

- **Reglas.** `idle` no usa la batería. La **regla ajustada** guarda el sol que sobra, compra en las horas baratas y elige sus parámetros con los datos de entrenamiento. Es la referencia.
- **Control predictivo** (MPC). En cada fila resuelve un problema de optimización con las 24 horas siguientes, aplica la primera decisión y vuelve a empezar. Usa un pronóstico que también puede fallar.
- **Agentes que aprenden en el simulador**: PPO y SAC.
- **Agentes que aprenden solo con registros de otros controles**: clonar lo que hicieron, IQL y CQL.
- **El mejor plan conocido.** Se calcula sabiendo el futuro. No compite: dice cuánto queda por ganar.

Todos juegan las mismas series, con la misma energía inicial, la misma batería y el mismo error de pronóstico. Entre lo que pide un control y lo que se ejecuta hay un **filtro**, que recorta lo que no cabe en los límites de los equipos, de la casa y de la comunidad. Los coches y los aparatos tienen además dos **presupuestos** de servicio, que se explican en la [formulación](formulacion.md#restricciones).

## Cómo se decide

«Gana», «mejora» y «empeora» se deciden siempre igual, con la diferencia de coste frente a la referencia:

- **gana o pierde** si el intervalo del 95 % queda entero a un lado de cero y la diferencia media pasa del 2 % del coste de la regla;
- **empata** si el intervalo cabe entero en ±2 %;
- en otro caso, **no se sabe**.

El intervalo es el más ancho de dos. El primero mide cuánto cambia el resultado entre semillas, que son entrenamientos repetidos con otro azar. El segundo sortea muchas veces, con repetición, las semillas y los tramos de tiempo (los meses de 2022), porque diez semillas que juegan los mismos meses no dicen qué pasaría en otros. Para hablar de viviendas o de climas nuevos se sortean comunidades en lugar de tramos. Las reglas, el MPC y el mejor plan no se entrenan, así que entre ellos solo cuenta el segundo.

Un control que no cumple va por detrás de uno que cumple, cueste lo que cueste. Cumplir es no pasarse del presupuesto de servicio ni dejar en lo ejecutado un exceso que se podía evitar.

## Las hipótesis

La última columna es el estudio que contesta cada una: `references` compara reglas, MPC y mejor plan; `online`, los agentes que aprenden en el simulador; `offline`, los que aprenden con registros; y `final` repite lo importante con datos que nadie ha visto.

| | Hipótesis | Se rechaza si | Estudio |
|---|---|---|---|
| H1 | El mejor plan conocido mejora un 5 % o más a la regla ajustada en la mayoría de los escenarios | lo hace en menos de la mitad | `references` |
| H2 | El MPC con un pronóstico realista gana a PPO y a SAC en condiciones conocidas: la misma clase de tarifa y de clima que al entrenar, y sin averías | el intervalo de la ventaja de un agente queda entero por encima de cero | `online`; se confirma en `final` |
| H3 | La ventaja del MPC sobre el mejor agente baja al empeorar el pronóstico y se invierte antes de duplicar su error | no hay cruce al evaluar a los dos con el error multiplicado por 0; 0,5; 1; 1,5 y 2 | `references` y `online`; `final` |
| H4 | El filtro deja en cero los excesos evitables y cuesta menos de un 1 %: lo que gasta de más la misma política con filtro que sin él, dividido entre el coste de la regla | queda exceso, cuesta más o interviene en más del 20 % de las horas | `online` |
| H5 | Los multiplicadores cumplen los presupuestos en al menos 8 de 10 semillas, y dejan de cumplirlos al cambiar el clima o las llegadas de los coches | cumplen también fuera, o no cumplen dentro | `online` y `final` |
| H6 | IQL y CQL superan a clonar solo cuando los registros llevan ruido | ganan más de un 2 % con los registros limpios del MPC, o no ganan con los otros | `offline` |
| H7 | Imitar al MPC con DAgger recupera el 80 % de lo que mejora a la regla y decide diez veces más deprisa | recupera menos, o no es diez veces más rápido. Si el MPC mejora menos de un 2 %, no hay de qué sacar una proporción y no se sabe | `offline` |
| H8 | FQE ordena bien 18 políticas cercanas a los datos (Spearman de 0,7 o más) y peor 18 lejanas; el muestreo por importancia no sirve para una semana | cerca, el intervalo de FQE queda entero por debajo de 0,7, o la importancia llega a 0,7 con 168 horas. Se sostiene si cerca llega a 0,7 y la diferencia con las lejanas queda entera por encima de cero | `offline` |
| H9 | Empezar desde la regla reduce a la mitad los pasos que hacen falta para superarla y no cambia el resultado final | el final difiere más de un 2 %, o no ahorra pasos | `online` |
| H10 | Copiar la misma política en las cuatro casas, sin decirles qué hace la comunidad, sube el pico que piden juntas | no sube | `online` |
| H11 | Variar las condiciones al entrenar mejora el peor 20 % de los escenarios y empeora el caso normal | mejora los dos o ninguno | `online` y `final` |
| H12 | La ventaja del MPC sobre la regla baja al pasar de filas de una hora a filas de 15 minutos | sube o se queda igual en las viviendas de Flandes | `final` |

- **Multiplicador** (H5): el precio de cada presupuesto, que sube mientras el agente se pasa y baja mientras le sobra.
- **DAgger** (H7): imitar a un maestro corrigiendo también en los estados a los que llega el alumno.
- **FQE y muestreo por importancia** (H8): dos maneras de estimar lo buena que es una política sin probarla, solo con registros. Spearman mide si ponen las políticas en el orden correcto. Sus intervalos salen de sortear políticas.

## En qué orden

1. `references` mide si queda margen (H1) antes de gastar tiempo en entrenar. Si el mejor plan mejora a la regla menos de un 5 %, el caso principal bajará el precio del desgaste de la batería, y se dirá.
2. Cada método se ajusta con el mismo presupuesto y con datos de validación. Lo que se publique de ahí llevará delante la palabra «validación», porque con esos números se elige y salen algo favorecidos.
3. Lo elegido se entrena con diez semillas nuevas.
4. Se escribe en Git qué se va a evaluar al final, y solo entonces se abren los datos de prueba. Se abren una vez.

## Lo que ya se había visto

Antes de repartir los datos en entrenamiento, validación y prueba se hizo un ensayo con las viviendas de 2022 de CityLearn. Entre ellas estaban las cuatro que ahora son de prueba (2, 4, 8 y 16). Con ese ensayo se eligieron la forma de la acción y los límites de 5,75 kW por casa y 14 kW para las cuatro. Ninguno de sus números se publica como resultado. La forma de la acción se volverá a comparar con validación, y los límites se probarán con otros valores usando solo entrenamiento.

Los ensayos previos dejan dos pistas en contra de lo que aquí se espera. En el caso fácil, solo con baterías, SAC llegó a la altura del MPC, así que H2 puede caer. Y en Flandes el mejor plan tenía más por ganar a 15 minutos que por horas, así que H12 también.
