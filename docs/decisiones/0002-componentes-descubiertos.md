# 2. Los componentes se descubren leyendo su carpeta

Aceptada el 28 de diciembre de 2026.

## Contexto

El proyecto va a tener muchas piezas intercambiables: escenarios, pronósticos, controles, capas de seguridad, algoritmos e indicadores. Lo normal es apuntarlas en una lista dentro del código, y esa lista acaba siendo el archivo que toca todo el mundo. Dos cambios que no tienen nada que ver chocan en ella, y es fácil olvidarse de apuntar algo o de probarlo.

## Decisión

Un módulo que ofrece algo declara `COMPONENT = Component("nombre", Ajustes, fabrica)`. `registry.discover` importa los módulos de una carpeta y encuentra esas declaraciones. No hay ninguna lista. Las órdenes de la línea de comandos funcionan igual: cada archivo de `commands/` es una orden.

El nombre del archivo es el del componente, con guiones bajos. Dos componentes con el mismo nombre, o uno en un archivo que se llama de otra manera, dan un error que dice qué archivos son.

Las pruebas de `tests/contracts/` descubren igual. Un componente nuevo queda comprobado sin escribir nada más.

### Quién importa a quién

Para que una pieza se pueda cambiar sin mirar las demás, las importaciones solo van en ciertas direcciones:

- **`contracts` no importa a nadie.** Son los tipos con los que se hablan todos. Si dependiera de algo, todos dependerían de ello.
- **`controllers` no importa `simulation` ni `scenarios`.** Un control que pudiera leer el banco vería el futuro sin querer.
- **`agents`, `networks` y `estimation` no saben que existe una comunidad.** Solo ven tensores. Así se prueban con problemas pequeños de solución conocida.
- **`evaluation` no importa `agents` ni `training`.** Una política aprendida se evalúa como cualquier otro control, sin trato especial.
- **`training` no importa `studies` ni `commands`**, que son quienes lo usan a él.
- **Solo `judge` importa CityLearn.** Si cambia su interfaz, cambia una carpeta.
- **Solo `sources` abre conexiones.** Lo demás funciona sin red, y una prueba ejecuta la demostración con los *sockets* inutilizados.

`tests/foundation/test_imports.py` recorre el código y falla si aparece una flecha prohibida. Ruff avisa además mientras se escribe.

## Consecuencias

- Descubrir una carpeta importa todos sus módulos. Si uno no se puede importar, falla todo lo que use esa carpeta. Es a propósito: un error al empezar es mejor que un control que desaparece de la tabla sin avisar.
- Por lo mismo, lo que tarda en cargar se importa dentro de la fábrica del componente y no al principio del archivo. Una prueba comprueba que `demo` no carga PyTorch ni CityLearn.
- El registro no sabe qué construye cada carpeta, así que `Choice.make` devuelve un `Any` y quien lo llama escribe el tipo que espera. Cada módulo termina con una línea como `_contract: type[Controller] = Idle`, con la que Pyright comprueba que la clase cumple su contrato.
- `Follow`, que ejecuta un plan, no es un componente: necesita el plan, y el plan lo hace un oráculo.

## Lo que se descartó

- **Una lista en el código**, por lo dicho arriba.
- **Un decorador que apunta la clase al importarla.** Alguien tiene que importar el módulo antes, así que hace falta la misma lista.
- **Los *entry points* de los paquetes de Python.** Sirven para que otros paquetes añadan piezas. Aquí todas están en este, y obligarían a reinstalarlo cada vez que se añade un archivo.
