"""P194E-only controller. No loss retries, no ts-58 or model operation.

Use the P194D one-shot procedure in a private globals dictionary. Bind BOTH
helper chains, the external verifier, and the actual worker before transport.
The controller hash and these pins must all occur on the same #30 comment.
"""
from hashlib import sha256
from pathlib import Path
import sys
from types import FunctionType

if __package__:
    from . import p194d_launch as old, p194e_probe as probe
else:
    import p194d_launch as old, p194e_probe as probe

HERE=Path(__file__).resolve().parent
RUN='p194e20261213'
ROOT='/home/h3-convrot-i8-'+RUN
WORKER='p194e_probe.py'
OUT=HERE/'ts194_p194e_20261213.json'
MARKER='h3-910a:r67:p194e:one-run'
PINS={WORKER:'a34e5772112d6deebf8939e1d619f8cca9575c9bf138c0d91de034b5d9912298',**probe.SOURCES}
CHECKER='6ee049f75c06222ae2d72ef05f672a1646b705e1799d26849c05c66ca391e8a4'
DRIVER='22252e4d992144c5f7f5b8651f66adc51ca585a16ddf3049e20e34d9c770f642'
HELPER='e5fdf73bef4e830dc172bb15ebbbaeb2e470ea5b7004ebf1c23e2d742787b1b6'
helpers,SSH,need=old.helpers,old.SSH,old.need


def local(fn):
    need(fn in (helpers.live,helpers.pack,helpers.registration),'unknown helper')
    for name,pin in {**PINS,'p194a_launch.py':helpers.CONTROLLER,'p194b_launch.py':HELPER,
                     'p194d_launch.py':DRIVER,'p194e_verify.py':CHECKER}.items():
        f=HERE/name
        need(f.resolve()==f and sha256(f.read_bytes()).hexdigest()==pin,'source changed: '+name)
    need(RUN==probe.RUN and Path(ROOT)==probe.ROOT and HERE==helpers.HERE==old.HERE and
         Path(probe.__file__).resolve()==HERE/WORKER and probe.PY==helpers.PY and
         SSH.SSH[-1]=='ts-194' and len(PINS)==5,'wrong target or scope')
    context={**fn.__globals__,'RUN':RUN,'ROOT':ROOT,'__file__':__file__,'WORKER':WORKER,
             'OUT':OUT,'FIXTURES':probe.FIXTURES,'SOURCES':PINS}
    return FunctionType(fn.__code__,context,fn.__name__,fn.__defaults__,fn.__closure__)


def live():
    return local(helpers.live)()


def launch(comment):
    need(not OUT.exists() and not OUT.is_symlink() and type(comment) is str and
         len(comment)==10 and comment.isdecimal(),'one shot only')
    local(helpers.pack)
    context={**old.launch.__globals__,'RUN':RUN,'ROOT':ROOT,'OUT':OUT,'WORKER':WORKER,
             'probe':probe,'local':local,'live':live,'PINS':PINS,'HELPER':DRIVER,
             'CHECKER':CHECKER,'MARKER':MARKER}
    return FunctionType(old.launch.__code__,context,'launch_p194e')(comment)


if __name__=='__main__':
    sys.exit(launch(*sys.argv[1:]))
