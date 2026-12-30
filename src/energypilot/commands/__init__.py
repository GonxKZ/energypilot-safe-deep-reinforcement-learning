"""One module for each command. ``cli`` loads them all and calls their ``register(app)``.

A module that reads files of ``configs/`` says which and with what shape: ``CONFIGS = {"training/*.yaml": Training}``.
"""
