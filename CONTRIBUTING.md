# Cómo contribuir

El código, los commits y los PR se escriben en inglés; la documentación, en español.

## Preparar el entorno

```bash
make setup                           # el programa, sus herramientas y PyTorch para CPU
uv run --no-sync pre-commit install  # mira formato, tamaño y contraseñas en cada commit
make check                           # lint, tipos y pruebas: lo mínimo antes de subir
```

`make` sin nada detrás enseña el resto de las órdenes. Las de seguridad (`make security`) y la imagen (`make image`) necesitan Docker. El CI ejecuta estas mismas órdenes, así que lo que pasa aquí pasa allí.

Pytest se salta tres clases de pruebas si no se piden: `integration` (instalan el paquete en otro sitio, construyen la imagen o leen datos descargados), `slow` (aprendizajes largos) y `gpu`. Se piden con `-m`, por ejemplo `uv run --no-sync pytest -m integration`.

Las pruebas de propiedades, las de Hypothesis, repiten siempre los mismos casos en el CI, para que un PR no falle por algo que no ha tocado. `make search` busca casos nuevos, y el CI lo hace cada semana. Si uno falla, el mensaje dice cómo repetirlo.

## Añadir un componente

Un componente es lo que un archivo de configuración puede nombrar: un escenario, un pronóstico, un control. Se añade con un archivo en su carpeta de `src/energypilot`, sin tocar ningún otro:

```python
class Night:
    """Fill the battery in the cheap hours of the night, whatever comes after."""

    name = "night-charge"
    causal = True
    ...


COMPONENT = Component("night-charge", Settings, lambda _: Night())
```

- **El archivo se llama como el componente**, con guiones bajos: este va en `controllers/night_charge.py`. Los que empiezan por `_` son auxiliares y nadie los busca.
- Los ajustes son una clase que hereda de `Settings`. Lleva el tipo de cada campo y, si se puede, un valor por defecto. Lo que diga el archivo tiene que ser de ese tipo: ni `true` ni `"7"` valen como número. Una tupla se escribe como una lista, y una ruta o una fecha, como un texto.
- Lo que tarda en cargar (PyTorch, CityLearn, pvlib) se importa dentro de la función que construye el componente. Si no, retrasaría todas las órdenes.
- Si necesita un archivo que no está en el ordenador, lanza `MissingData` con el nombre del archivo y la orden que lo trae.

| Carpeta | Lo que construye |
|---|---|
| `scenarios` | `ScenarioBank`: todo lo que le pasa a la comunidad haga lo que haga el control |
| `forecasting` | `ForecasterFactory`: recibe el banco y devuelve un `Forecaster` |
| `controllers` | `Controller`: ve una `View` y devuelve una `Order` |
| `oracles` | `Oracle`: conoce el futuro y devuelve un `Plan` |
| `safety` | `SafetyLayer`: recibe lo pedido y los límites, y dice qué se ejecuta |
| `agents` | `LearnerFactory`: un algoritmo de aprendizaje, que solo ve tensores |
| `metrics` | `Metric`: un número por escenario |

Con el archivo en su sitio, `energypilot components` lo lista y `tests/contracts/` lo comprueba: formas, tipos, valores finitos, que un episodio nuevo no altere a los demás y que ningún control use el futuro. Las comprobaciones se pueden llamar también desde otra prueba, por ejemplo para pasarle a un control ajustes que no son los normales:

```python
from tests.contracts.check_controls import check_controller

check_controller(MyControl(horizon=48))
```

## Añadir una configuración

Cada archivo de `configs/` tiene dueño, y una prueba los valida todos:

- los de `configs/scenarios/`, `controllers/`, `safety/` y `studies/` son un solo componente, `{ name, settings }`, de la carpeta de código que se llama igual;
- los demás los declara en `CONFIGS` el módulo de `commands/` que los lee. `evaluate` declara `budgets.yaml`, `demo.yaml` y `evaluation/*.yaml`.

Un archivo que no es de nadie hace fallar la prueba.

## Quién importa a quién

`tests/foundation/test_imports.py` recorre el código y falla si alguien se salta estas reglas:

- `contracts` no importa nada del proyecto;
- `controllers` no importa `simulation` ni `scenarios`: un control solo recibe lo que se puede saber;
- `agents`, `networks` y `estimation` no importan `simulation`, `scenarios` ni `environment`;
- `evaluation` no importa `agents` ni `training`, y `training` no importa `studies` ni `commands`;
- solo `judge` importa CityLearn, y solo `sources` puede abrir una conexión.

## Ramas, commits y PR

- Las ramas se llaman `feat/…`, `fix/…`, `docs/…`; los commits siguen [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/): `fix(simulation): keep the peak of a finished copy`.
- El PR cuenta qué faltaba, qué se ha hecho, qué se descartó y cómo se ha comprobado. Lo que cambie para quien usa el programa va también en «Unreleased» de [CHANGELOG.md](CHANGELOG.md).
- La rama principal solo exige una comprobación, `required`, que espera a todas las demás.

## Dependencias

`uv.lock` fija las versiones y el [archivo de Dependabot](.github/dependabot.yml) propone las nuevas cada semana, cuando llevan siete días publicadas. Las imágenes de las herramientas del `Makefile` se cambian a mano, con la versión y el resumen SHA-256 juntos. Si una dependencia trae una licencia que nadie ha leído, `make licences` falla: se lee y, si vale, se apunta en [.github/trivy.yaml](.github/trivy.yaml) con el motivo.

## Publicar una versión

1. En un PR: `uv version 0.2.0`, y en el CHANGELOG, «Unreleased» pasa a llamarse `[0.2.0]`.
2. Con el PR ya en `main`, una etiqueta `v0.2.0` sobre ese commit.

`release.yml` comprueba que la etiqueta, el paquete y el CHANGELOG dicen la misma versión, repite las pruebas, construye el paquete y crea la versión en GitHub con la huella SHA-256 de cada archivo. Lanzado a mano hace lo mismo sin publicar nada.
