# 6. El filtro proyecta con una cuenta exacta, no con una capa aprendida

Aceptada el 30 de diciembre de 2026.

## Contexto

Un control puede pedir más de lo que cabe, y un agente que está aprendiendo lo hace a menudo. Alguien tiene que decidir qué se ejecuta en su lugar. Se le piden tres cosas:

- **Que no falle nunca**, sea cual sea la petición. La conexión de una casa no puede depender de lo bien que haya salido un entrenamiento.
- **Que cambie poco.** Si el control se equivoca en un kilovatio, corregirlo no debe estropear lo demás.
- **Que sea rápida.** Al entrenar, cada fila se filtra para cientos de comunidades a la vez.

El problema ayuda. Todos los límites de una fila son sumas de potencias, y están uno dentro de otro: el de cada equipo, el de su casa y el de la comunidad. Además se conocen, porque los dan los equipos y el contrato con la distribuidora.

## Decisión

Se ejecuta la potencia admisible más cercana a la pedida, es decir, su proyección. Como los límites están encajados, la solución tiene una forma conocida: a todos los equipos se les quita la misma cantidad, a los de una casa que está en su límite se les quita otra más, y cada uno se para en su extremo. Solo hay que encontrar esas cantidades.

La suma de las potencias baja a tramos rectos según crece lo que se quita. El método de Newton acierta en un paso en cuanto está en el tramo bueno, y por eso el resultado es exacto y no aproximado. Está en `safety/_nearest.py`, compilado con numba como el simulador, y trata cada comunidad por separado.

La proyección queda **fuera de la red**: para el agente es parte del entorno. El crítico aprende con lo que se pidió y con lo que pasó después.

Cuando lo pedido está muy lejos de lo que cabe, corregirlo no tiene sentido. Entonces el escudo pone en su lugar lo que haría una regla sencilla, y también lo proyecta.

## Consecuencias

- La garantía no depende de datos ni de entrenamiento, y se puede demostrar caso a caso. Una prueba comprueba las condiciones de optimalidad de 10.000 casos al azar y compara cada uno con [OSQP](https://osqp.org), un resolvedor general de este tipo de problemas.
- Filtrar una fila cuesta [bastante menos que simularla](../seguridad-de-control.md#cuánto-tarda), así que no frena el entrenamiento.
- La garantía es de **la fila que se decide**. La [guía](../seguridad-de-control.md#qué-no-garantiza) dice qué queda fuera.
- Muchas peticiones distintas acaban en la misma potencia, así que el agente no distingue unas de otras por lo que pasa después. La recompensa resta por eso un poco cuando hay que corregir (`correction`).
- Los cargadores que no arrancan con poca potencia no encajan en la cuenta exacta. Se añade una regla que los para de uno en uno.
- Si algún día un límite dejara de ser una suma encajada, como la tensión de un cable compartido, habría que cambiar de método.

## Lo que se descartó

- **Una capa que aprende los límites.** [Dalal y otros (2018)](https://arxiv.org/abs/1801.08757) corrigen la acción con un modelo lineal aprendido de datos anteriores. Es útil cuando nadie sabe cómo responde el sistema. Aquí los límites se conocen, y aprenderlos solo añadiría su error.
- **Proyectar dentro de la red**, para que el gradiente atraviese la proyección, como hacen [Chen y otros (2021)](https://arxiv.org/abs/2105.08881) con la energía de un edificio y con inversores. [Markgraf y otros (2025)](https://arxiv.org/abs/2509.12833) comparan las dos maneras: con mejoras, la de dentro iguala o supera a la de fuera, y tarda entre 3 y 12 veces más. Dejarla fuera sirve además para cualquier algoritmo y también para las reglas.
- **Optimizar la política con restricciones**, como en CPO ([Achiam y otros, 2017](https://arxiv.org/abs/1705.10528)). Las cumple casi del todo y de media, no en cada fila. Para los presupuestos de una semana sí vale una idea parecida, con multiplicadores.
- **Escudos construidos con lógica temporal** ([Alshiekh y otros, 2017](https://arxiv.org/abs/1708.08611)). Necesitan describir el entorno con estados contables, y aquí las potencias son continuas. De ahí se conserva la idea de vigilar y sustituir.
- **Un filtro que mira al futuro** ([Wabersich y Zeilinger, 2018](https://arxiv.org/abs/1812.05506)). Comprobaría que después de esta fila siempre queda una salida. Para la conexión no hace falta: parar los equipos siempre es una salida, salvo que la demanda sola ya se pase. Serviría para los plazos de los coches, pero tendría que fiarse del pronóstico, con el margen que mide la [tercera decisión](0003-el-filtro-mide.md).
- **Castigar los excesos en la recompensa y nada más.** Enseña a evitarlos y no los impide.
