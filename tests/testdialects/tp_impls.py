from kirin import interp
from testdialects.thirdparty import *  # noqa: F403  norm, phase as bare names
from testdialects.tp_dialect import d, Norm, Phase

@d.register
class Impl(interp.MethodTable):
    @interp.impl(Norm)
    def norm(self, _, frame, stmt):
        return (norm(frame.get(stmt.x)),)  # noqa: F405

    @interp.impl(Phase)
    def phase(self, _, frame, stmt):
        return (phase(frame.get(stmt.x)) + norm(frame.get(stmt.x)),)  # noqa: F405
