import concurrent.futures,subprocess,json
from pathlib import Path
d=Path('tflt/.planning/phase13_2/llama32_3b_instruct/gate_e_1519_k2_ppu_resume01')
def get(c):
 name=c['group_id'];base='oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/ll32k2p02/output/groups/'
 with (d/('readback/'+name+'.log')).open('w') as log:
  return subprocess.call(['ossutil','-e','oss-cn-zhangjiakou.aliyuncs.com','cp','-r','--size-only','--no-progress','-j','32',base+name+'/',str(d/'readback'/name)+'/'],stdout=log,stderr=log)
print(list(concurrent.futures.ThreadPoolExecutor(12).map(get,json.load((d/'package/config.json').open())['cells'])))
