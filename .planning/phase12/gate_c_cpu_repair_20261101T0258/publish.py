import pathlib,json,subprocess,sys
p=pathlib.Path(__file__).parent/sys.argv[1];root=json.loads((p/'deployment.json').read_text())['oss_root'];cli='/Users/singularity/.local/bin/ossutil';endpoint='oss-cn-zhangjiakou.aliyuncs.com'
def run(args):
 r=subprocess.run([cli,*args,'-e',endpoint],capture_output=True,text=True,timeout=90)
 if r.returncode:raise RuntimeError(r.stderr[:500]+r.stdout[:500])
 return r.stdout
listing=run(['ls',root]);assert 'Object Number is: 0' in listing or 'Object Number is: 0' in listing.replace('  ',' '),listing[:300]
rd=p/'published_readback';rd.mkdir()
for name in ['start.py','runtime.tar.gz','config.json','raw_sources.json']:
 run(['cp',str(p/name),root+name]);run(['cp',root+name,str(rd/name)])
 assert (p/name).read_bytes()==(rd/name).read_bytes()
(p/'publication.json').write_text(json.dumps({'status':'EXACT_READBACK','files':['start.py','runtime.tar.gz','config.json','raw_sources.json'],'output_root':root},indent=2))
print('PUBLISHED_AND_READBACK',root)
