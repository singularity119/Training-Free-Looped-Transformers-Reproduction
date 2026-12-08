import pathlib,json,tarfile,io,datetime,shutil,subprocess
P=pathlib.Path(__file__).parent;repo=P.parents[2];old=P.parent/'gate_c_cpu_seal_20261031T165755Z'
replace=['src/tflt/__init__.py','src/tflt/loopscope/phase12_followup_scoring.py','src/tflt/loopscope/phase12_followup_scoring_knowledge.py']
extra='src/tflt/loopscope/phase12_parser_resources.py'
with tarfile.open(old/'runtime.tar.gz') as tin,tarfile.open(P/'runtime.tar.gz','w:gz') as tout:
 for member in tin.getmembers():
  data=tin.extractfile(member).read() if member.isfile() else None
  if member.name in replace:data=(repo/member.name).read_bytes();member.size=len(data)
  tout.addfile(member,io.BytesIO(data) if data is not None else None)
 data=(repo/extra).read_bytes();member=tarfile.TarInfo(extra);member.size=len(data);tout.addfile(member,io.BytesIO(data))
# Preserve exact frozen semantic functions: changes are imports and error diagnostics only.
(P/'runtime_changes.json').write_text(json.dumps({'base_commit':'eedccbc92a4a4836909b7117c67828494cb52b5a','replaced_files':replace,'added_files':[extra],'parser_rules':'unchanged','memory_limit_bytes':512*1024*1024},indent=2))
for mode in ['preflight','formal']:
 p=P/mode;p.mkdir(exist_ok=True)
 jindo='/jindofs_temp/users/557030/tflt/phase12/gate_c/cpu_repair_20261101T0258_'+mode
 oss='oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase12/gate_c/cpu_repair_20261101T0258_'+mode+'/'
 cfg=json.loads((old/'config.json').read_text());cfg['cpu_output_root']=jindo
 if mode=='formal':cfg['preflight_root']=jindo.removesuffix('formal')+'preflight'
 (p/'config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2))
 shutil.copyfile(old/'raw_sources.json',p/'raw_sources.json');shutil.copyfile(P/'runtime.tar.gz',p/'runtime.tar.gz');shutil.copyfile(repo/'scripts/loopscope/phase12_cpu_seal.py',p/'start.py')
 (p/'deployment.json').write_text(json.dumps({'oss_root':oss,'jindo_root':jindo,'mode':mode},indent=2))
 sub=json.loads((old/'submission.json').read_text());sub['entry_file']=jindo+'/start.py';sub['training_start_params']=' --root '+jindo+' --mode '+mode
 # Same resolved image observed on the previous job, instead of a potentially drifting alias.
 sub['training_image_path']='hub.docker.alibaba-inc.com/cro-aispace/quake:torch-2.10-cuda128-cudnn9-rocky9-train-v2.0-20260820'
 sub['job_name']='expr_p5_i4_r2_'+('p' if mode=='preflight' else 's')+'_20261101025800'
 sub['model_task_desc']=('LoopScope解析修复预检：同5006886镜像、CPU-8/六并行，验证轻量导入、512MiB限制、固定Python哈希种子及失败阻断；复用17035 raw校验身份，仅抽样盲解析，不推理不评分。' if mode=='preflight' else 'LoopScope五基准CPU盲封存重提：修复PyTorch隐式导入与512MiB地址空间冲突，固定Python哈希种子并增加工程失败阻断；同镜像预检通过，复用全部17035 raw，CPU-8六并行，不推理不评分，旧失败产物保留。')
 (p/'submission.json').write_text(json.dumps(sub,ensure_ascii=False,indent=2))
 cmd=['/Users/singularity/.local/bin/quakecmd','train']
 for k,v in sub.items():cmd+=['--'+k,str(v)]
 (p/'submit_command.json').write_text(json.dumps(cmd,ensure_ascii=False,indent=2))
 submit=(old/'submit_once.py').read_text();start=submit.index("old=p.parent/");end=submit.index("with (p/'submission_started.json')")
 submit=submit[:start]+"old=p.parent/'old_stop_readback.json'\nassert json.loads(old.read_text())['data']['jobStatus']=='STOPPED'\n"+submit[end:]
 if mode=='formal':submit=submit.replace("with (p/'submission_started.json')", "assert json.loads((p.parent/'preflight'/'verified_preflight.json').read_text())['status']=='PREFLIGHT_PASS'\nwith (p/'submission_started.json')")
 (p/'submit_once.py').write_text(submit)
 print(mode,sub['job_name'],len(sub['job_name']),oss)
