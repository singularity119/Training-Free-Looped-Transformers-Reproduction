from pathlib import Path
from tokenizers import Tokenizer
root=Path('/Users/singularity/Desktop/tflt_digai')
tokenizer=Tokenizer.from_file(str(root/'资产/数据/phase12/gate_b_20261026T1040Z/tokenizer/tokenizer.json'))
def decode(ids):
 return tokenizer.decode(ids,skip_special_tokens=False)
