"""Monitor a read-only parser process; never submit or retry jobs."""
import json
from pathlib import Path
import subprocess
import sys

b = Path(sys.argv[1])
p = json.loads((b/'local-process.json').read_text())
result = subprocess.run(['ps','-p',str(p['pid']),'-o','command='],capture_output=True,text=True)
live = result.returncode == 0 and 'phase14_gpqa_two_parsers.py' in result.stdout
done = b/p.get('completion_artifact', 'prepared/prepare_summary.json')
state = 'success' if done.exists() else 'running' if live else 'failed'
print(json.dumps(dict(tasks=[dict(id='local-parse-'+str(p['pid']), state=state)],validation='pending')))
