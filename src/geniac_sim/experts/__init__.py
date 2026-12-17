"""Scripted experts (privileged: they read the simulator state). They make demonstrations; they are not valid
submissions."""


def make_expert(env, **kwargs):
    """The scripted expert for the environment's task and number of mugs."""
    env = env.unwrapped
    task = env.task.name
    if task not in ("table", "circle"):
        raise ValueError(task)
    if env.n_mugs > 1:
        from .multi import CircleSequence, TableSequence

        return (TableSequence if task == "table" else CircleSequence)(env, **kwargs)
    if task == "table":
        from .table import TableExpert

        return TableExpert(env, **kwargs)
    from .circle import CircleExpert

    return CircleExpert(env, **kwargs)
