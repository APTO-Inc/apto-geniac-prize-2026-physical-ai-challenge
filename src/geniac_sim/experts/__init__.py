"""Scripted experts (privileged: they read the simulator state). They make demonstrations; they are not valid
submissions."""


def make_expert(env, **kwargs):
    """The scripted expert for the environment's task."""
    task = env.unwrapped.task.name
    if task == "table":
        from .table import TableExpert

        return TableExpert(env, **kwargs)
    if task == "circle":
        from .circle import CircleExpert

        return CircleExpert(env, **kwargs)
    raise ValueError(task)
