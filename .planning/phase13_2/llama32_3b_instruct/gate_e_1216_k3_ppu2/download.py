import concurrent.futures,subprocess,json
from pathlib import Path
d=Path('tflt/.planning/phase13_2/llama32_3b_instruct/gate_e_1216_k3_ppu2')
(d/'readback').mkdir(exist_ok=True)
def get(c):
 name=c['group_id'];base='oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/ll12k3p2/output/groups/'
 with (d/('readback/'+name+'.log')).open('w') as log:
  return subprocess.check_call(['ossutil','-e','oss-cn-zhangjiakou.aliyuncs.com','cp','-r','--size-only','--no-progress','-j','32',base+name+'/',str(d/'readback'/name)+'/'],stdout=log,stderr=log)
print(list(concurrent.futures.ThreadPoolExecutor(12).map(get,json.load((d/'package/config.json').open())['cells'])))
