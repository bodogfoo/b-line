#!/usr/bin/env python3
"""Run the installed Hermes agent in a disposable, local-only profile."""
import json, os, subprocess, tempfile, time
from pathlib import Path

PROMPT = ('Use todo_list once to write a single pending task with id "g31" and content "Verify cache". '
          'Then call todo_list with no arguments to read it back. Only after checking both results, '
          'reply with exactly the content of that pending task, without quotes or punctuation.')

def run(port=8099):
    with tempfile.TemporaryDirectory(prefix='glimmer-check-') as temp:
        home = Path(temp)
        profile = home/'.hermes'
        profile.mkdir(mode=0o700)
        command = [str(Path.home()/'.hermes/hermes-agent/venv/bin/python3')]
        facts = list((Path.home()/'.hermes'/'installs').glob('*/facts.json'))
        if len(facts)==1:
            venv = Path(json.loads(facts[0].read_text())['packages']['venv']['environment'])
            command = [str(venv/'bin'/'python3')]
        config = Path(__file__).with_name('config.yaml').read_text().replace(':8099/', f':{port}/')
        (profile/'config.yaml').write_text(config)
        env = dict(HOME=temp, HERMES_HOME=str(profile), PATH=os.environ['PATH'],
                   OPENAI_BASE_URL=f'http://127.0.0.1:{port}/v1', OPENAI_API_KEY='local-only',
                   LANG='C.UTF-8', NO_COLOR='1', NO_PROXY='127.0.0.1,localhost',
                   HTTPS_PROXY='http://127.0.0.1:1', HTTP_PROXY='http://127.0.0.1:1')
        start = time.monotonic()
        p = subprocess.run([*command,str(Path(__file__).with_name('agent_task.py').resolve()),PROMPT],
            env=env,cwd=temp,capture_output=True,text=True,timeout=300)
        report=home/'report.json'
        data=json.loads(report.read_text()) if report.exists() else {}
        results=[]
        for row in data.get('tools',[]):
            try:
                result=json.loads(row['content'])
            except (ValueError,TypeError):
                continue
            if isinstance(result,dict) and 'todos' in result:
                results.append(result)
        answer=(data.get('output') or '').strip()
        calls=data.get('calls',[])
        valid_calls = (len(calls)==2 and all(c.get('name')=='todo_list' for c in calls)
                       and json.loads(calls[-1]['arguments'])=={})
        valid = valid_calls and len(data['tools'])==2 and len(results)==2 and all(r.get('revision')==1 and len(r['todos'])==1 and
            all(r['todos'][0].get(k)==v for k,v in dict(id='g31',content='Verify cache',status='pending').items())
            for r in results)
        passed = p.returncode==0 and valid and answer=='Verify cache'
        print(json.dumps(dict(passed=passed,returncode=p.returncode,seconds=round(time.monotonic()-start,3),
            output=answer,tool_calls=calls,todo_results=results,errors=p.stderr[-1200:] if not passed else '')))
        return 0 if passed else 1

if __name__=='__main__':
    raise SystemExit(run())
