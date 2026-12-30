# 3. El filtro mide y la política no

Aceptada el 28 de diciembre de 2026.

## Contexto

Un control decide al empezar la fila, cuando aún no sabe cuánto van a gastar las casas ni cuánto sol va a haber en ella. Después actúa la capa de seguridad, que tiene que garantizar que la comunidad no se pasa del límite **en esa fila**. ¿Qué sabe ella de la demanda?

Si solo supiera lo mismo que el control, tendría que dejar un margen para su error de pronóstico. Ese margen se puede medir. Con seis viviendas de entrenamiento de CityLearn 2022 (5, 6, 7, 9, 11 y 17) se pueden formar 15 comunidades de cuatro. En ellas, la demanda menos el sol sube más de **5,5 kW** de una hora a la siguiente una de cada cien veces (es la mediana de las 15; van de 4,8 a 5,9). El límite común es de 14 kW. Un filtro que se fiara de la última medida tendría que dejar sin usar casi el 40 % de la conexión para acertar 99 de cada 100 horas.

Una instalación real no funciona así. El inversor y el cargador miden la potencia de la casa y corrigen en segundos, mucho antes de que acabe la hora.

## Decisión

La potencia media de la fila la conocen los equipos y la capa de seguridad. El control, no.

- `view()` enseña al control la demanda y el sol de la fila **anterior**.
- `request(order)` sigue al contador con la demanda de la fila en curso, como haría el inversor.
- `limits()` resta esa misma demanda al decir cuánto cabe, y `safety.rule` decide con eso.

## Consecuencias

- La garantía vale para la potencia media de la fila, que es lo que limita y cobra una tarifa. No dice nada de los picos de unos segundos dentro de ella.
- Se supone que las cuatro casas se comunican en segundos. Es una condición de los resultados y se dirá con ellos.
- La política se entrena y se evalúa sin ver la demanda de la fila. Si la viera, los resultados serían mejores que los que daría en una casa.
- Lo que la demanda se pasa sola no lo puede evitar ningún equipo. El filtro lo apunta en `residual_kw`, y no cuenta como un fallo del control.
- Una prueba cambia las series desde una fila y comprueba que ni la vista ni la orden de ningún control causal cambian en ella.

## Lo que se descartó

- **Un filtro que pronostica y deja un margen**, por la potencia que desperdicia.
- **Enseñar a la política la demanda de la fila**, porque nadie la conoce al empezar.
