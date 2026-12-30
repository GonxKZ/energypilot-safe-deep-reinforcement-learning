# 5. La política manda un suelo a la batería, no una potencia

Aceptada el 30 de diciembre de 2026.

## Contexto

Una política da números entre −1 y 1, y hay que decidir qué significan para una batería. Lo habitual es leer el número como una potencia: 0,4 en una batería de 5 kW es cargar a 2 kW durante toda la fila.

El problema es que la política decide al empezar la hora, sin saber cuánto va a gastar la casa en ella ([tercera decisión](0003-el-filtro-mide.md)). Con una potencia fija, todo lo que se equivoque su pronóstico se compra o se vierte. Una instalación real no trabaja así: el inversor lee el contador y corrige en segundos.

Antes de escribir este entorno se comparó, en un piloto, qué aprende el mismo algoritmo con tres formas de leer los números. Es SAC, con diez semillas por forma, en viviendas del conjunto de CityLearn 2022 y sin coche. La tabla dice cuánto ahorra cada una frente a dejar la batería quieta, con el desgaste ya descontado, y la desviación entre semillas:

| Qué mandan los números | Tras 34.128 pasos de gradiente | Tras 4.416 |
|---|---|---|
| **Un suelo** | 22,4 ± 0,2 % | 22,4 ± 0,4 % |
| Un suelo y un techo | 22,3 ± 0,1 % | 20,2 ± 0,2 % |
| Una potencia fija | 7,7 ± 0,9 % | 0,5 ± 1,1 % |

En las mismas semanas, una regla ajustada ahorraba un 21,4 %, el control predictivo con un pronóstico realista, un 22,2 %, y el mejor plan posible, un 25,5 %.

## Decisión

El número de la batería es su **suelo**: la potencia mínima, como parte de la nominal. Por encima de él, el inversor sigue al contador de la casa y nunca compra de más.

- Con −1 sale el autoconsumo de siempre.
- Con 0, la batería guarda lo que tiene y solo absorbe lo que sobra del sol.
- Con un número positivo, carga a propósito.

El número de un coche o de un electrodoméstico sigue siendo una potencia, porque no hay ningún contador que seguir.

Las otras formas se quedan en el código como ajustes (`band`, `power` y `residual`), para volver a compararlas. Están descritas en [el documento del entorno](../entorno.md#qué-puede-decir-la-política).

## Consecuencias

- El error de pronóstico de la hora en curso lo corrige el inversor. A la política le queda lo que sí depende del plan: cuándo guardar y cuándo comprar.
- Una política que no ha aprendido nada ya empieza cerca de una regla razonable. Se nota en la segunda columna: con un suelo se llega al resultado final con una octava parte de los pasos.
- Una política con suelo no puede dejar de absorber el sol que sobra. Solo importaría si vender ese sol valiera más que guardarlo, y para eso está `band`.
- Quien aprende de un registro tiene que saber con qué forma se escribieron los números, así que cada registro la lleva. Una orden que dio otro control se convierte en el suelo más parecido.

## Hasta dónde vale el piloto

Se hizo antes de repartir las viviendas entre entrenamiento, validación y prueba, y usó también las que luego quedaron para la prueba. Sirve para elegir una forma, no como resultado. La comparación se repite con las viviendas de validación, y la que se publique será esa.

## Lo que se descartó

- **Una potencia fija como forma normal**, por lo que dice la tabla.
- **Un suelo y un techo como forma normal.** Llega al mismo sitio y tarda más, porque hay un número más que aprender.
- **Corregir la orden de una regla** (`residual`) como forma normal. El resultado dependería de la regla de debajo, y aquí se compara lo que aprende un agente por su cuenta.
