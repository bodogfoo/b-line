"""Child process for smoke.py, using Hermes directly without starting a gateway."""
from pathlib import Path
from run_agent import AIAgent
from hermes_cli.config import load_config
import json, sys

cfg = load_config()['model']
agent = AIAgent(provider='custom', base_url=cfg['base_url'], api_key='local-only',
    model=cfg['default'], api_mode='chat_completions', enabled_toolsets=['todo'],
    max_iterations=5, max_tokens=1024, quiet_mode=True, skip_memory=True,
    skip_context_files=True, skip_background_review=True, stream_delta_callback=lambda *_:None)
try:
    result=agent.run_conversation(sys.argv[1])
    rows=[m for m in result['messages'] if m.get('role')=='tool']
    calls=[c['function'] for m in result['messages'] if m.get('role')=='assistant'
           for c in (m.get('tool_calls') or [])]
    Path('report.json').write_text(json.dumps(dict(output=result.get('final_response'),tools=rows,calls=calls)))
finally:
    agent.close()
