"""Read the same NoNewPrivs control via prctl on hosts with older procfs."""


def install(namespace_module):
    anchor='print(json.dumps(checks))'
    assert namespace_module.PROBE_SOURCE.count(anchor)==1
    readback=r'''
import ctypes
# Linux PR_GET_NO_NEW_PRIVS. Read the active control after privilege drop
# and exec, from PID 1 inside the same candidate namespace.
libc=ctypes.CDLL(None,use_errno=True)
flag=libc.prctl(39,0,0,0,0)
if flag not in (0,1):
    raise OSError(ctypes.get_errno(), 'PR_GET_NO_NEW_PRIVS failed')
observed=checks['process_controls'].get('NoNewPrivs')
if observed is not None and observed != str(flag):
    raise RuntimeError('procfs and prctl NoNewPrivs disagree')
checks['process_controls']['NoNewPrivs']=str(flag)
checks['no_new_privs_readback']={'prctl':flag,'procfs':observed}
'''
    namespace_module.PROBE_SOURCE=namespace_module.PROBE_SOURCE.replace(anchor,readback+'\n'+anchor)
