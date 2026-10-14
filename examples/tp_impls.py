from kirin import interp
from thirdparty import *          # norm, phase as bare names
from tp_dialect import d, Norm, Phase

@d.register
class Impl(interp.MethodTable):
    @interp.impl(Norm)
    def norm(self, _, frame, stmt):
        return (norm(frame.get(stmt.x)),)

    @interp.impl(Phase)
    def phase(self, _, frame, stmt):
        return (phase(frame.get(stmt.x)) + norm(frame.get(stmt.x)),)
