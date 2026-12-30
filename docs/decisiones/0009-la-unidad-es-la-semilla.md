# 9. La unidad es la semilla, y no la casilla

Aceptada el 30 de diciembre de 2026.

## Contexto

Entrenar un agente tiene azar: con otra **semilla** sale otra política, mejor o peor. Por eso se entrenan diez, y cada una juega todos los escenarios. El resultado es una tabla con una fila por semilla y una columna por escenario. Diez semillas y ocho escenarios son 80 casillas.

Lo fácil es tomar las casillas por 80 datos y calcular con ellos el intervalo. No lo son: las ocho de una fila vienen de la misma política, y si salió mala, las ocho son malas. Contarlas por separado hace creer que se sabe mucho más de lo que se sabe.

Se puede medir. Se inventan 1.000 tablas en las que la ventaja verdadera es 1 y la mitad de la variación viene de la semilla, y se cuenta en cuántas el intervalo t del 95 % contiene ese 1:

| Datos con que se calcula | Acierta |
|---|---:|
| la media de cada semilla, 10 | 94,2 % |
| las casillas, 80 | 63,3 % |

Hay otro engaño, en sentido contrario. Las diez semillas juegan los mismos meses. Pueden estar todas de acuerdo y equivocarse juntas, porque con otros meses habría salido otra cosa. En 300 tablas de doce meses que se parecen poco entre sí, con semillas casi iguales, el intervalo por semillas acierta el 15,7 % de las veces. El que vuelve a sortear también los meses, el 92,7 %.

## Decisión

- **De cada semilla se usa un solo número**: su ventaja media sobre la referencia, restando escenario a escenario. De esos números sale el intervalo t.
- **Hay un segundo intervalo**, que sortea 10.000 veces, con repetición y a la vez, las semillas y los tramos de tiempo (los meses de 2022). Un tramo se sortea entero, porque sus escenarios comparten el tiempo que hizo.
- **El veredicto lo decide el más ancho de los dos.** El primero dice si el método es estable; el segundo, si el resultado aguanta con otros meses.
- **Entre controles que nadie entrena** no hay semillas, así que solo cuenta el segundo.
- **Para hablar de viviendas o climas nuevos** se sortean comunidades en lugar de tramos. Con menos de ocho de unos o de otras, el intervalo se publica como orientativo.

Lo calcula `statistics/compare.py`. Una prueba repite las dos medidas de arriba y comprueba que este documento dice lo mismo.

## Consecuencias

- Más escenarios no sustituyen a más semillas. Para afirmar algo de un agente hacen falta diez entrenamientos, y con menos el resultado se llama exploratorio.
- Con un solo tramo de tiempo y una sola comunidad no hay segundo intervalo. Entonces el veredicto es «no se sabe», aunque la diferencia sea grande.
- Los intervalos salen más anchos que si se contaran casillas, y habrá más «no se sabe».
- Un entrenamiento que fracasa una vez de cada diez puede no aparecer en ningún intervalo. Por eso se publican siempre la peor semilla, los puntos de todas y cuántas fracasan, con su intervalo exacto.
- El sorteo usa siempre la misma secuencia de azar, para que la tabla salga igual al repetirla.

## Lo que se descartó

- **Contar casillas**, por lo dicho arriba.
- **El intervalo por semillas solo.** Es el que se usa en casi todas partes, y con pocos meses promete de más.
- **La media intercuartílica como resultado principal.** Quita la cuarta parte de los valores de cada extremo, así que esconde los entrenamientos que fracasan. Se da al lado de la media, desde diez semillas.
