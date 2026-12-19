"""Single-slot text endpoint for B-Line Muse. Never executes model-proposed tools."""

import signal
import codecs, datetime, json, os, re, subprocess, sys, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from jinja2.sandbox import ImmutableSandboxedEnvironment

MODEL = "glimmer-b70"
lock = threading.Lock()


def reject(msg):
    raise ValueError(msg)


def load_template(folder):
    src = (Path(folder) / "chat_template.jinja").read_text()
    src = re.sub(
        r"{%(-?)\s*(?:end)?generation\s*(-?)%}",
        r"{%\1 set _generation = true \2%}",
        src,
    )
    env = ImmutableSandboxedEnvironment()
    env.globals.update(
        raise_exception=reject,
        strftime_now=lambda fmt: datetime.date.today().strftime(fmt),
    )
    env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False, **kw)
    return env.from_string(src)


def render(template, req):
    msgs = req["messages"]
    if not isinstance(msgs, list) or not msgs:
        reject("empty messages")
    for m in msgs:
        if m["role"] not in ("system", "user", "developer", "assistant", "tool"):
            reject("unsupported role")
        if isinstance(m.get("content"), list) and any(
            p["type"] not in ("text", "input_text", "output_text") for p in m["content"]
        ):
            reject("text only")
        for call in m.get("tool_calls") or []:
            f = call["function"]
            if isinstance(f["arguments"], str):
                f["arguments"] = json.loads(f["arguments"])
    if os.getenv("GLIMMER_SYSTEM"):
        msgs = [dict(role="system", content=os.environ["GLIMMER_SYSTEM"])] + msgs
    return template.render(
        bos_token="<|begin_of_text|>",
        messages=msgs,
        tools=req.get("tools"),
        reasoning_effort=req.get("reasoning_effort", "low"),
        response_format=req.get("response_format") or {},
        add_generation_prompt=True,
    )


def parse_call(name, body, schemas):
    if name not in schemas:
        reject("undeclared tool")
    match = re.fullmatch(
        r'\s*<atem:function_calls>\s*<atem:invoke name="([^"]+)">\s*(.*?)\s*</atem:invoke>\s*</atem:function_calls>\s*',
        body,
        re.S,
    )
    if not match or match[1] != name:
        reject("malformed tool call")
    schema = schemas[name]
    args = {}
    rest = match[2]
    while rest:
        p = re.match(
            r'<atem:parameter name="([^"]+)">(.*?)</atem:parameter>\s*', rest, re.S
        )
        if not p or p[1] in args:
            reject("invalid parameter")
        key, val = p.groups()
        props = schema.get("properties", {})
        if key not in props and schema.get("additionalProperties") is False:
            reject("unknown parameter")
        typ = props.get(key, {}).get("type", "string")
        if typ != "string":
            val = json.loads(val, parse_constant=reject)
            types = {
                "integer": (int,),
                "number": (int, float),
                "boolean": (bool,),
                "array": (list,),
                "object": (dict,),
                "null": (type(None),),
            }
            if type(val) not in types.get(typ, ()):
                reject("invalid argument type")
        args[key] = val
        rest = rest[p.end() :]
    if set(schema.get("required", [])) - args.keys():
        reject("missing required argument")
    return dict(
        id="call_" + uuid.uuid4().hex,
        type="function",
        function=dict(name=name, arguments=json.dumps(args)),
    )


def generate(req):
    prompt = render(tpl, req)
    schemas = {
        t["function"]["name"]: t["function"].get("parameters", {})
        for t in req.get("tools") or []
    }
    limit = int(req.get("max_completion_tokens") or req.get("max_tokens") or 2048)
    temp = float(req.get("temperature", 0))
    if not 1 <= limit <= ctx or not 0 <= temp <= 2:
        reject("invalid limit or temperature")
    if (
        req.get("n", 1) != 1
        or req.get("stop")
        or req.get("tool_choice", "auto") != "auto"
    ):
        reject("unsupported generation option")
    worker.stdin.write(
        json.dumps(
            dict(
                prompt=prompt,
                limit=limit,
                temp=temp,
                seed=int(req.get("seed") or 0) % 2**32,
            )
        )
        + "\n"
    )
    worker.stdin.flush()
    first = worker.stdout.readline().split()
    if not first:
        raise RuntimeError("worker exited")
    if first[0] == "OVERFLOW":
        reject("context exceeded, prompt tokens " + first[1])
    _, n, cached = first
    decoder = codecs.getincrementaldecoder("utf8")("replace")
    dest = None
    buf = ""
    calls = []
    count = reasoning = 0
    t0 = time.monotonic()
    error = None
    ttft = 0
    spec = {}
    last = t0
    while True:
        line = worker.stdout.readline().rstrip()
        if not line:
            raise RuntimeError("worker lost")
        if line in ("STOP", "LENGTH"):
            break
        if line.startswith("SPEC "):
            _, proposed, accepted, draft_ms, verify_ms = line.split()
            spec = dict(draft_n=int(proposed),draft_n_accepted=int(accepted),
                        draft_ms=float(draft_ms),verify_ms=float(verify_ms))
            continue
        count += 1
        last = time.monotonic()
        if count == 1:
            ttft = last - t0
        if error:
            continue
        piece = decoder.decode(bytes.fromhex(line[2:]))
        try:
            if piece == "<|eom|>":
                if dest not in ("self", "user", "commentary"):
                    calls.append(parse_call(dest, buf, schemas))
                buf = ""
                dest = None
            elif dest is None:
                buf += piece
                if buf.endswith("<|message|>"):
                    m = re.fullmatch(
                        r"(?:<\|start\|>assistant)? to=([^\s<>]+)<\|message\|>", buf
                    )
                    if not m:
                        reject("invalid recipient header")
                    dest = m[1]
                    buf = ""
            elif dest in ("self", "user", "commentary"):
                if dest == "self":
                    reasoning += 1
                if piece:
                    yield {"reasoning_content" if dest == "self" else "content": piece}
            else:
                buf += piece
        except ValueError as exc:
            error = exc
    if error:
        raise error
    if line == "STOP" and dest not in (None, "self", "user", "commentary"):
        calls.append(parse_call(dest, buf, schemas))
    if calls and line == "STOP":
        yield dict(tool_calls=[dict(index=i, **call) for i, call in enumerate(calls)])
    yield (
        "length" if line == "LENGTH" else "tool_calls" if calls else "stop",
        dict(
            prompt_tokens=int(n),
            completion_tokens=count,
            total_tokens=int(n) + count,
            prompt_tokens_details=dict(cached_tokens=int(cached)),
            completion_tokens_details=dict(reasoning_tokens=reasoning),
        ),
        dict(**spec,prompt_ms=ttft * 1000, predicted_ms=(last - t0 - ttft) * 1000),
    )


class Handler(BaseHTTPRequestHandler):
    def reply(self, data, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def do_GET(self):
        if worker.poll() is not None:
            return self.reply({"status": "failed"}, 503)
        if self.path == "/health":
            return self.reply(dict(status="ok"))
        if self.path == "/v1/models":
            return self.reply(
                dict(
                    object="list",
                    data=[
                        dict(
                            id=MODEL,
                            object="model",
                            owned_by="local",
                            max_model_len=ctx,
                        )
                    ],
                )
            )
        self.reply({}, 404)

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.reply({}, 404)
        started = False
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size <= 16777216:
                reject("invalid body size")
            req = json.loads(self.rfile.read(size))
            if req.get("model") != MODEL:
                reject("wrong model")
            stream = req.get("stream", False)
            base = dict(
                id="chatcmpl-" + uuid.uuid4().hex,
                created=int(time.time()),
                model=MODEL,
                object="chat.completion.chunk" if stream else "chat.completion",
            )
            msg = dict(role="assistant", content="")
            disconnected = False

            def send(obj):
                nonlocal disconnected
                if disconnected:
                    return
                try:
                    self.wfile.write(
                        (
                            "data: "
                            + (obj if isinstance(obj, str) else json.dumps(obj))
                            + "\n\n"
                        ).encode()
                    )
                except OSError:
                    disconnected = True

            with lock:
                for delta in generate(req):
                    if stream and not started:
                        started = True
                        try:
                            self.send_response(200)
                            self.send_header("Content-Type", "text/event-stream")
                            self.end_headers()
                        except OSError:
                            disconnected = True
                        send(
                            dict(
                                base,
                                choices=[
                                    dict(
                                        index=0,
                                        delta=dict(role="assistant"),
                                        finish_reason=None,
                                    )
                                ],
                            )
                        )
                    if isinstance(delta, tuple):
                        finish, usage, timings = delta
                        break
                    if stream:
                        send(
                            dict(
                                base,
                                choices=[
                                    dict(index=0, delta=delta, finish_reason=None)
                                ],
                            )
                        )
                    else:
                        for k, v in delta.items():
                            if k == "tool_calls":
                                for c in v:
                                    c.pop("index")
                                msg[k] = v
                            else:
                                msg[k] = msg.get(k, "") + v
            if stream:
                send(
                    dict(
                        base,
                        choices=[dict(index=0, delta={}, finish_reason=finish)],
                        usage=usage,
                        timings=timings,
                    )
                )
                send("[DONE]")
            else:
                self.reply(
                    dict(
                        base,
                        choices=[dict(index=0, message=msg, finish_reason=finish)],
                        usage=usage,
                        timings=timings,
                    )
                )
        except Exception as e:
            err = dict(error=dict(message=str(e)))
            if started:
                send(err)
                send("[DONE]")
            else:
                self.reply(
                    err,
                    400 if isinstance(e, (ValueError, KeyError, TypeError)) else 500,
                )


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    binary, folder, context, port = sys.argv[1:]
    ctx = int(context)
    tpl = load_template(folder)
    worker = subprocess.Popen(
        [binary, folder, context],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        if worker.stdout.readline().strip() != "READY":
            raise RuntimeError("worker startup failed")
        print("B-Line Muse ready", port, flush=True)
        ThreadingHTTPServer(("127.0.0.1", int(port)), Handler).serve_forever()
    finally:
        worker.terminate()
        worker.wait()
