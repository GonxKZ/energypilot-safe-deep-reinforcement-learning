# 7. Un problema lineal con HiGHS y sin variables enteras

Aceptada el 30 de diciembre de 2026.

## Contexto

El [control predictivo](../control-predictivo.md) busca un plan de un día en cada fila. Hay que elegir qué clase de problema resuelve y con qué programa.

Casi todo lo que hace una casa se puede escribir con sumas: la factura, el pico, el desgaste, la energía que entra y la que sale. Dos reglas de los equipos no:

- una batería no carga y descarga a la vez;
- un cargador está parado o da al menos su potencia mínima.

Con **variables enteras**, que aquí solo valen cero o uno, las dos se escriben exactas. A cambio, el resolvedor tiene que probar combinaciones, y nadie garantiza cuántas. Con una por batería y otra por coche en cada fila, cuatro viviendas y 24 filas necesitan 192.

## Decisión

El problema es lineal y lo resuelve [HiGHS](https://github.com/ERGO-Code/HiGHS) con el método símplex.

**La batería no necesita enteras.** Cargar y descargar a la vez tira energía, así que solo sale a cuenta si alguien paga por tirarla: con precios por debajo de cero. Para el sol que sobra y no se puede vender no hace falta, porque el problema ya deja desaprovecharlo sin coste. [Prat, Lusby y Pinson](https://arxiv.org/abs/2508.12999) dan condiciones para quitar esta regla sin cambiar el resultado, y siguen valiendo con precios negativos y con pérdidas. Aquí no se comprueban de antemano: `mpc` cuenta las filas en que ocurre (`overlaps`). La comunidad inventada no tiene precios negativos, y en sus 3.360 decisiones medidas no ha ocurrido ninguna vez.

**El cargador se resuelve por pasadas.** Se quita la regla, se mira en qué filas el plan pide menos del mínimo, se decide cuáles se encienden y se vuelve a resolver. Frente al plan de las enteras, en 668 decisiones de la comunidad inventada, cuesta lo mismo en la mitad, un 0,2 % más en el percentil 95 y un 1,4 % más en la peor. La factura de la semana sube un 0,4 %.

**HiGHS** es libre (licencia MIT), se instala con `pip` y se maneja desde Python sin montar el problema cada vez. Sobre todo, el símplex puede seguir desde la solución anterior. Su [guía](https://ergo-code.github.io/HiGHS/dev/guide/further/) dice que es el único de sus métodos que lo hace. De una fila a la siguiente cambian los precios y los topes, no la matriz, y la solución nueva se parece a la vieja. Con 24 filas bastan 38 pasos del símplex en vez de 360, y 1,4 ms en vez de 3,0. Con 96 filas, 54 en vez de 1.430, y 4,4 ms en vez de 12,6.

## Consecuencias

- Un control que decide en milisegundos se puede evaluar en miles de semanas, y puede enseñar a otro por imitación.
- El plan no es el mejor posible cuando hay cargadores con un mínimo. Se dice cuánto se pierde.
- El mismo problema, con todas las filas de un escenario, da el plan con el futuro conocido (`window-lp`).
- Todo lo que se añada tiene que caber en sumas. La curva de carga cabe porque es cóncava: cuanto más llena está la batería, menos admite. Una que no lo sea se rechaza.

## Lo que se descartó

- **Variables enteras.** Con 24 filas, cada decisión tarda 72 ms de media y 368 la peor, aunque se pare a un 0,1 % del óptimo. Las pasadas tardan 2,7 de media en la misma máquina: 27 veces menos por un 0,4 % de la factura. Con 96 filas no se ha medido. Han servido para saber cuánto se pierde, y las pruebas las usan de juez.
- **Un resolvedor de problemas cuadráticos.** Es lo habitual en control predictivo cuando se penaliza el cuadrado de una desviación. Aquí todo se paga en dinero por kWh o por kW, así que no hay ningún cuadrado.
- **`scipy.optimize.linprog`.** Lleva HiGHS dentro, pero monta el problema en cada llamada y no puede seguir desde la solución anterior. Las pruebas lo usan para otra cosa: el mismo problema, escrito de otra manera, tiene que costar lo mismo.
- **Un lenguaje para escribir problemas de optimización**, como Pyomo o CVXPY. Ahorra unas líneas y añade una dependencia entre el control y su resolvedor.
