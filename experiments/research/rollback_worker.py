if __name__=="__main__": raise SystemExit("Archived host deployment example")
"""Revert the named live release while holding the benchmark lock."""
from deploy_worker import drop,base
from search import P,unit,idle,warm_router
import fcntl,subprocess,sys,re

def reload_router():
    subprocess.run(['systemctl','--user','daemon-reload'],check=True)
    unit('restart')
    warm_router()

def revert(ref,apply=False):
    if not re.fullmatch('[0-9a-f]{12}',ref):
        raise ValueError('Expected a release ID')
    conf=f'[Service]\nExecStart=\nExecStart={base/ref}/start default\n'
    if drop.read_text()!=conf:
        raise RuntimeError('Unexpected override')
    if not apply:
        print('Verified override. Use --apply to restore the original router.')
        return
    if not idle():
        raise RuntimeError('Load Qwen and wait until idle before reverting')
    drop.unlink()
    try:
        reload_router()
    except BaseException:
        with drop.open('x') as f:f.write(conf)
        reload_router()
        raise

if __name__=='__main__':
    with (P/'.trial.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        revert(sys.argv[1],sys.argv[2:]==['--apply'])
