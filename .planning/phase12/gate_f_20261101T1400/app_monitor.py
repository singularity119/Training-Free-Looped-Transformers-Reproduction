"""Use the installed app-tools MCP transport when CLI has no daemon route."""
import importlib.util
import json
import os
from pathlib import Path
import selectors
import subprocess
import time
import uuid

P=Path(__file__).resolve().parent
SERVER='/Applications/ChatGPT.app/Contents/Resources/plugins/openai-bundled/plugins/codex-app-tools/server.mjs'
NODE='/Applications/ChatGPT.app/Contents/Resources/cua_node/bin/node'


def app_send(thread_id,message):
    child=subprocess.Popen([NODE,SERVER],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL,text=True,bufsize=1)
    selector=selectors.DefaultSelector()
    selector.register(child.stdout,selectors.EVENT_READ)
    deadline=time.monotonic()+50
    sequence=0

    def send(value):
        child.stdin.write(json.dumps(value)+'\n');child.stdin.flush()

    def request(method,params):
        nonlocal sequence
        sequence+=1
        send(dict(jsonrpc='2.0',id=sequence,method=method,params=params))
        while time.monotonic()<deadline:
            if not selector.select(timeout=max(0,deadline-time.monotonic())):
                raise TimeoutError('app_tools_timeout')
            line=child.stdout.readline()
            if not line:
                raise RuntimeError('app_tools_closed')
            value=json.loads(line)
            if value.get('id')==sequence:
                if 'error' in value:raise RuntimeError('app_tool_protocol_error:'+json.dumps(value['error']))
                return value['result']
        raise TimeoutError('app_tools_timeout')

    try:
        request('initialize',dict(protocolVersion='2024-11-05',capabilities={},clientInfo=dict(name='phase12-gate-f-monitor',version='1')))
        send(dict(jsonrpc='2.0',method='notifications/initialized'))
        listed=request('tools/list',{})
        tool=next(row['name'] for row in listed['tools'] if row['name']=='send_message_to_thread')
        result=request('tools/call',dict(name=tool,arguments=dict(threadId=thread_id,prompt=message),
                       _meta={'x-codex-turn-metadata':{'thread_id':'01a19744-72df-74f0-a538-38bf02592fcd','turn_id':'monitor-'+str(uuid.uuid4())}}))
        if result.get('isError'):raise RuntimeError('app_message_rejected')
        return result
    finally:
        selector.close()
        child.terminate()
        try:child.wait(timeout=3)
        except subprocess.TimeoutExpired:child.kill();child.wait()


def notify(config,message):
    try:
        result=app_send(config['thread_id'],message)
        evidence=dict(recipient=config['thread_id'],mechanism='installed_app_tools_MCP',result=result)
        name='app_delivery_'+str(time.time_ns())+'.json'
        (P/name).write_text(json.dumps(evidence,ensure_ascii=False,indent=2))
        return 'queued_agent_unconfirmed'
    except (FileNotFoundError,PermissionError):return 'not_started'
    except Exception:return 'delivery_unknown'


if __name__=='__main__':
    spec=importlib.util.spec_from_file_location('watch_template','/Users/singularity/.codex/skills/script-task-monitor/scripts/watch.py')
    watch=importlib.util.module_from_spec(spec);spec.loader.exec_module(watch)
    Original=watch.Watch
    class AppWatch(Original):
        def __init__(self,root,config):super().__init__(root,config,notifier=notify)
    watch.Watch=AppWatch
    watch.main()
