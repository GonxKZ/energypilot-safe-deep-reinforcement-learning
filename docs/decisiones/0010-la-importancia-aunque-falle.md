# 10. La importancia se incluye aunque se espere que falle

Aceptada el 30 de diciembre de 2026.

## Contexto

Para saber cuánto valdría una política que nadie ha ejecutado hay dos familias de métodos. `fitted-q` aprende de los registros qué se obtiene desde cada estado. El muestreo por importancia no aprende nada: da más peso a las ventanas en las que el control que grabó hizo lo mismo que habría hecho la política. No tiene sesgo, y con esa ventaja es la referencia de la teoría.

El precio lo pone el horizonte. El peso de una ventana es un producto con un factor por fila, así que unas pocas ventanas acaban contando por todas. Si una política gaussiana se aparta del registro $\delta$ desviaciones en cada uno de sus $d$ números, tras $T$ filas cuenta esta parte de las ventanas:

```math
e^{-d\,T\,\delta^2}
```

Con cinco números y una décima de desviación, después de un día queda el 30 %. Después de una semana, el 0,02 %: de 140 ventanas no queda ni una.

## Decisión

`importance` y `doubly-robust` tienen las mismas opciones que `fitted-q`, leen los mismos datos y se publican a su lado, también cuando fallan. Hay tres motivos:

- **Es el único contraste de `fitted-q`.** Un ajuste se equivoca sin avisar, y casi siempre a favor de la política que menos se parece al registro. Los pesos no dependen de ningún ajuste. Donde aún queda muestra, que es a un día y con políticas cercanas, corrigen ese error o al menos lo enseñan.
- **Para decir que no sirve hay que medirlo.** La hipótesis H8 dice que a una semana no sirve. Sin el método en el proyecto no habría forma de rechazarla.
- **Comprueba el resto.** En un problema de tres filas se conoce el valor exacto, y la importancia lo da sin aprender nada. Con ese problema se prueban las densidades, los intervalos y los presupuestos.

Quien lo use tiene dos avisos. Con menos de 30 ventanas efectivas, el veredicto es «no hay estimación fiable» y dice cuántas quedaban. Y si en alguna fila no queda ninguna, la versión normalizada no da ningún número, porque no hay entre quién repartir el peso.

## Consecuencias

- Todo registro tiene que guardar la densidad de la acción propuesta (`log_mu`). Sin ella no se sabe tampoco si la política se sale de los datos, y ningún estimador contesta.
- El control que graba tiene que probar cosas. Uno que siempre hace lo mismo no permite estimar a otro.
- La versión normalizada es la de fábrica. Tiene un sesgo pequeño y mucho menos ruido.
- Cuesta poco: los tres estimadores comparten lo que se calcula de cada política.

## Lo que se descartó

- **No incluirla y citar los artículos.** El problema del horizonte está publicado ([Liu y otros, 2018](https://arxiv.org/abs/1810.12429)), pero cuánto queda depende de los datos y de las políticas de este proyecto.
- **Recortar los pesos grandes.** Baja el ruido a cambio de un sesgo que nadie mide. El número parecería bueno justo cuando no lo es.
- **Pesar los estados en vez de las ventanas**, como propone ese artículo. Evita el producto, pero hay que aprender otra función, con sus propios ajustes y sin datos con los que elegirlos.
- **Mezclar el modelo y los pesos según su error** ([Thomas y Brunskill, 2016](https://arxiv.org/abs/1604.00923)). Con cinco semanas no se puede estimar ese error con la precisión que pide la mezcla.
