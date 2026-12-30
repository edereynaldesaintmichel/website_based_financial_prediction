"""Resume the original FP8 recipe with the fastest measured, gradient-checked retention setting."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from results.ettin_fp8_opt.stage import HERE, PATCH, stage

OUT=HERE/'study110'
RUN=Path('runs/ettin_fp8')
LOCK=Path('/tmp/ettin_gpu.lock')
CMD='results.ettin_fp8_opt.resume_best'


def event(*args):
    print(time.asctime(),*args,flush=True)


def choose():
    direct=json.loads((OUT/'direct.json').read_text())
    reference=json.loads((HERE/'s110_normal_0_a.json').read_text())
    assert reference['inputs']['start']==110000
    assert reference['inputs']['patch']==hashlib.sha256(PATCH.read_bytes()).hexdigest()
    options=[]
    for p in sorted(HERE.glob('s110_normal_*.json')):
        r=json.loads(p.read_text())
        n=r['fp8_tail']
        if n not in (0,3,6,7) or r['inputs']!=reference['inputs'] or r['rng']!=reference['rng']:
            continue
        if not all(i[4:]==j[4:] for i,j in zip(r['metrics'],reference['metrics'],strict=True)):
            continue
        if r['geglu']['over_range'] or r['precision']['at_limit'] or r['final']['estimated_free_at_peak']<2*2**30:
            continue
        checks=[row for row in direct if row['tail']==n]
        if sorted(row['size'] for row in checks)!=[2,2,32,32]:
            continue
        if not all(row['compared']==182 and not row['different'] and row['totals_equal']
                   and row['monitor_equal'] and row['relative_error']==0 for row in checks):
            continue
        options.append((r['wall_ms'],n))
    event('Qualified timings (ms, segments)',options)
    return min(options)[1] if options else 0


def train(n,execute):
    import mlm_training_pipeline as package
    with stage() as target:
        package.__path__.insert(0,str(target))
        from mlm_training_pipeline import annual_fp8, annual_engine, annual_train
        assert all(Path(m.__file__).parent==target for m in [annual_fp8,annual_train,annual_engine])
        sys.argv=['annual_fp8','--resume','--fp8-tail',str(n)]
        if execute:
            sys.argv.append('--execute')
        annual_fp8.main()


def last():
    with (RUN/'training.jsonl').open('rb') as f:
        f.seek(-8192,2)
        return json.loads(f.read().splitlines()[-1])


def launch(cmd,fd):
    old=(RUN/'training.jsonl').stat().st_size
    event('Starting',cmd)
    with open('logs/annual_fp8.log','ab') as out:
        p=subprocess.Popen([sys.executable,'-u','-m',*cmd],stdout=out,stderr=out,
                           stdin=subprocess.DEVNULL,pass_fds=(fd,),start_new_session=True)
    event('Trainer PID',p.pid)
    start=time.monotonic()
    while p.poll() is None:
        if (RUN/'training.jsonl').stat().st_size>old and last()['step']>110000:
            event('Training confirmed',last()['step'])
            anchor=Path('runs/ettin_fp8_study110/anchor.pt')
            if anchor.exists() and anchor.samefile(RUN/'resume.pt'):
                anchor.unlink()
            return p.wait()
        if time.monotonic()-start>540:
            event('Launch timeout')
            p.terminate()
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            return 1
        time.sleep(3)
    return p.returncode


def supervise():
    with LOCK.open('a') as f:
        event('Queued behind FP8 timing jobs')
        fcntl.flock(f,fcntl.LOCK_EX)
        if last()['step']!=110000 or not (RUN/'resume.pt').exists():
            event('Run has moved on, leaving it alone')
            return
        try:
            n=choose()
        except Exception as exc:
            event('Selection failed',repr(exc))
            n=0
        decision=dict(step=110000,segments=n,patch=hashlib.sha256(PATCH.read_bytes()).hexdigest())
        (OUT/'selected.json').write_text(json.dumps(decision,indent=2))
        event('Using original recipe and retained segments',n)
        if n:
            status=launch([CMD,'--train',str(n)],f.fileno())
            if status==0 or status<0 or last().get('failure'):
                event('Trainer finished or stopped',status)
                return
            event('Patched process failed',status,'falling back to original')
        launch(['mlm_training_pipeline.annual_fp8','--execute','--resume'],f.fileno())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--train',type=int,choices=(3,6,7))
    parser.add_argument('--queue',action='store_true')
    cli=parser.parse_args()
    if cli.queue:
        supervise()
    elif cli.train:
        train(cli.train,True)
    else:
        train(choose(),False)
