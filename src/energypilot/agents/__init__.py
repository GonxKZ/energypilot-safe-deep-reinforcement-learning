"""The algorithms that learn a control. They only see tensors of ``contracts/learning.py`` and know nothing about energy.

Each one is a component with its own file. Naming them does not load PyTorch, which takes long and is an optional
dependency: it is imported when a learner is built. What they share is in the modules that start with ``_``.
"""
