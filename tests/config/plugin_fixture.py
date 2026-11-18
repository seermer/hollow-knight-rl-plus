"""A local plugin module for tests: replaces a built-in and adds a new step."""

from hollow_knight_rl_plus.components.after import ResetNoise


class LoudResetNoise(ResetNoise):
    pass


def register(ctx):
    ctx.component(LoudResetNoise, name="ResetNoise", group="step")  # later registration wins


class BadSource:
    """A source whose describe() disagrees with its constructed spec (for the 07 §2 step-7 check)."""

    def __init__(self, buffer):
        from hollow_knight_rl_plus.data.sources import BufferSource

        self._inner = BufferSource(buffer)
        self.spec = self._inner.spec

    @classmethod
    def describe(cls, cfg, env_spec, sources):
        return env_spec  # missing the sampling keys the constructed source adds

    def sample(self, request):
        return self._inner.sample(request)

    def feedback(self, batch):
        self._inner.feedback(batch)
