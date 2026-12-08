from pathlib import Path
import fcntl,json,time,subprocess,os
b=Path(__file__).resolve().parent
lock=(b/'resume.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
intent=b/'recovery_intent.json';assert not intent.exists()
r=b.parent/'nebula/attempts/resume_20261118182041/readback_20261119T013846Z/verified/canonical_index.jsonl'
while True:
 if (b/'prepared_20261119/preparation.json').exists():event='BLIND_REVIEW_READY';break
 def alive(pid):
  try: os.kill(pid,0);return True
  except ProcessLookupError:return False
 if not alive(54241) and not r.exists():event='CHECK_READBACK';break
 if not alive(42528) and not (b/'prepared_20261119/preparation.json').exists():event='CHECK_EXTRACTION';break
 time.sleep(30)
intent.write_text(json.dumps({'event':event}));msg=f'{event}：请检查 {b}/prepared_20261119 与回读验证结果，确认接收后按用户授权直接完成匿名复核、封存、评分及四表交付。'
p=subprocess.run(['codex','queue','--thread','01a1c16f-eb6b-7c53-80a6-afa475e7ba74','--message',msg,'--resume'],capture_output=True,text=True,timeout=60);(b/'recovery_receipt.json').write_text(json.dumps(dict(code=p.returncode,output=p.stdout+p.stderr),ensure_ascii=False))
