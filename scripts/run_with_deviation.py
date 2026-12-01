"""Dated deviation 2026-11-28: a Gemini reply with no message and 0 output tokens is stored as an empty answer."""
import os
import sys

sys.path.insert(0, os.getcwd())
from ase import __main__ as cli
from ase import clients

MODEL = "google/gemini-4-argon"
MARK = "no_message_deviation"


def patch(model_id, body):
    try:
        choices = body["choices"]
        usage = body["usage"]
        hit = (model_id == MODEL and len(choices) == 1 and choices[0]["message"] is None
               and usage["completion_tokens"] == 0 and usage["prompt_tokens"] is not None)
    except (KeyError, IndexError, TypeError):
        return body
    if hit:
        choices[0]["message"] = {"content": ""}
        choices[0]["finish_reason"] = MARK
        print("DEVIATION applied: empty Gemini reply stored as empty answer", file=sys.stderr, flush=True)
    return body


original_init = clients.ProxyClient.__init__


def init(self, *args, **kwargs):
    original_init(self, *args, **kwargs)
    send = self.transport

    def transport(*call):
        body, seconds = send(*call)
        return patch(self.model_id, body), seconds

    self.transport = transport


clients.ProxyClient.__init__ = init


def selftest():
    def reply(message, out):
        return {"choices": [{"message": message, "finish_reason": ""}],
                "usage": {"prompt_tokens": 10, "completion_tokens": out, "total_tokens": 10 + out}}

    def ask(model, body):
        env = {"MODEL_PROXY_URL": "http://x.invalid", "MODEL_PROXY_API_KEY": "x"}
        client = clients.ProxyClient(model, env=env, transport=lambda *a: (body, 1.0))
        return client.complete("s", "u", 5, {})

    got = ask(MODEL, reply(None, 0))
    assert got.text == "" and got.finish_reason == MARK
    assert ask(MODEL, reply({"content": "ok"}, 1)).text == "ok"
    for model, body in ((MODEL, reply(None, 3)), ("other/model", reply(None, 0)), (MODEL, {"usage": {}})):
        try:
            ask(model, body)
        except clients.InfraError:
            continue
        raise AssertionError("a fault outside the rule was accepted")
    print("selftest passed")


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        selftest()
    else:
        sys.exit(cli.main(sys.argv[1:]))
