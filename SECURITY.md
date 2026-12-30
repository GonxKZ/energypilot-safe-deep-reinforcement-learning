# Seguridad

## Avisar de un fallo

Usa el [aviso privado de vulnerabilidades](https://github.com/GonxKZ/energypilot-safe-deep-reinforcement-learning/security/advisories/new) de GitHub, no una incidencia pública. Cuenta qué versión o commit has usado, cómo se repite y qué puede conseguir alguien con ello.

El proyecto aún no tiene versiones publicadas. Los arreglos van a la rama `main`.

## Qué puede salir mal

EnergyPilot es un programa local: no abre puertos ni manda órdenes a ningún equipo. Lo que recibe de fuera es esto:

| Entrada | Qué se hace con ella |
|---|---|
| Archivos de configuración | Se leen con el cargador seguro de PyYAML, que no crea objetos de Python, y se validan antes de usar nada: claves, tipos y nombres de componentes. Se rechazan los que multiplican sus valores con alias, los que anidan sin fin y las comunidades inventadas de más de 2.000.000 de filas; compararlas con ese tamaño ocupa hasta 1,7 GB de memoria. Los mensajes de error no pasan a la terminal los caracteres con los que se le dan órdenes |
| Dependencias | Versiones y huellas fijas en `uv.lock`. No se aceptan versiones publicadas en los tres últimos días |
| Pesos de redes neuronales | Hoy no se carga ninguno. Una regla de Semgrep prohíbe `pickle` y `torch.load` sin `weights_only=True` |

Un componente es código de Python que se ejecuta al descubrirlo. No copies en `src/energypilot` archivos que no hayas leído.

Cada comparación guarda en `runs/` la orden tal como se escribió, con sus rutas, y el modelo del procesador y de las tarjetas gráficas. Git no sube esa carpeta. Si vas a publicar una, mira antes su `manifest.json`.

Cada PR pasa por Gitleaks (contraseñas en el historial), Bandit y Semgrep (código peligroso), pip-audit y Trivy (dependencias con fallos conocidos y licencias), y actionlint, zizmor y Hadolint (flujos de trabajo e imagen). También se ejecutan cada semana, porque aparecen avisos nuevos aunque aquí no cambie nada. `make security` hace lo mismo en local. Trivy y Semgrep cuentan a sus autores cómo se usan si no se les dice que no; aquí van con ese aviso apagado.
