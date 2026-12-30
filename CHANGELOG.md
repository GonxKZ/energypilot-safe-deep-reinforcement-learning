# Changelog

What changes for whoever uses EnergyPilot, newest first. Versions follow [semantic versioning](https://semver.org).

## [Unreleased]

- `energypilot demo` compares two rules in an invented community. It needs no data, no network and no graphics card.
- `energypilot evaluate` plays the controls of a configuration file in the same scenarios. It tells what each one costs
  and how much it uses the two service budgets, and keeps with the result its configuration, commit, versions and machine.
- `energypilot components` lists what a configuration can name. A new file in its folder is enough to add a component.
- A configuration is checked whole before anything runs. The message says which key of which file is wrong.
- The simulator moves many communities at once. Its batteries follow the equations of CityLearn 3.10.3.
- There is a container image that runs the demo without network and without privileges.
