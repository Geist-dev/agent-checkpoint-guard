"""Read-only, offline regression checks for complete function-tool message histories."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from decimal import Decimal
import json
from pathlib import Path
import re
import sys
from typing import Any

VERSION = "1.0.0"
MAX_BYTES = 20 * 1024 * 1024
FORMATS = ("openai", "anthropic")
NAME = re.compile(r"[A-Za-z0-9_-]{1,128}\Z")


class Invalid(ValueError):
    """Unsupported or invalid history, with a value-free diagnostic."""
    def __init__(self, path: str, code: str):
        self.path, self.code = path, code
        super().__init__(f"{path}: {code}")


@dataclass(frozen=True)
class Diagnostic:
    code: str
    path: str
    candidate_path: str | None = None
    tool: str | None = None


@dataclass(frozen=True)
class Step:
    kind: str
    path: str
    value: Any
    # The canonical payload is internal. Do not write it to logs.


def require(condition: bool, path: str, code: str):
    if not condition:
        raise Invalid(path, code)


def obj(v, p, permitted=None):
    require(isinstance(v, dict), p, "OBJECT_REQUIRED")
    if permitted is not None:
        require(v.keys() <= set(permitted), p, "UNSUPPORTED_FIELD")
    return v


def arr(v, p):
    require(isinstance(v, list), p, "ARRAY_REQUIRED")
    return v


def string(v, p, *, nonempty=False):
    require(isinstance(v, str) and (not nonempty or bool(v)), p, "STRING_REQUIRED")
    return v


def tool_name(v, p):
    require(isinstance(v, str) and NAME.fullmatch(v) is not None, p, "UNSUPPORTED_TOOL_NAME")
    return v


def strict_json(s, p):
    def pairs(xs):
        result = {}
        for k, v in xs:
            if k in result:
                raise Invalid(p, "DUPLICATE_JSON_KEY")
            result[k] = v
        return result

    def constant(_):
        raise Invalid(p, "NONFINITE_NUMBER")

    try:
        # Decimal keeps even very long decimal tokens exact.
        return json.loads(s, object_pairs_hook=pairs, parse_float=Decimal, parse_constant=constant)
    except (ValueError, RecursionError, ArithmeticError) as e:
        if isinstance(e, Invalid):
            raise
        raise Invalid(p, "MALFORMED_JSON") from None


def canonical(v, p):
    """Type-tag JSON so True never equals 1; keep numbers exact."""
    if v is None:
        return ("null",)
    if type(v) is bool:
        return ("bool", v)
    if isinstance(v, str):
        return ("string", v)
    if type(v) is int or isinstance(v, Decimal):
        require(not isinstance(v, Decimal) or v.is_finite(), p, "NONFINITE_NUMBER")
        return ("number", v)
    if type(v) is float:
        require(v == v and abs(v) != float("inf"), p, "NONFINITE_NUMBER")
        return ("number", Decimal(str(v)))
    if isinstance(v, list):
        return ("array", tuple(canonical(x, p) for x in v))
    if isinstance(v, dict):
        require(all(isinstance(k, str) for k in v), p, "STRING_KEY_REQUIRED")
        return ("object", tuple((k, canonical(v[k], p)) for k in sorted(v)))
    raise Invalid(p, "NOT_JSON")


def arguments(v, p, *, encoded=False):
    val = strict_json(string(v, p), p) if encoded else v
    return canonical(obj(val, p), p)


def identifier(v, p):
    return string(v, p, nonempty=True)


def record_call(calls, seen, ident, name, args, p):
    require(ident not in seen, p, "DUPLICATE_CALL_ID")
    seen.add(ident)
    calls[ident] = (name, args, p)


def record_result(calls, results, ident, content, p):
    require(ident in calls, p, "UNKNOWN_RESULT_ID")
    require(ident not in results, p, "DUPLICATE_RESULT_ID")
    results[ident] = (content, p)


def bind(calls, results, p):
    # Dict iteration preserves call order. IDs are intentionally not included
    # in the canonical output; each result is attached before IDs are erased.
    require(calls.keys() == results.keys(), p, "INCOMPLETE_BATCH")
    return tuple((name, args, results[ident][0], cp, results[ident][1])
                 for ident, (name, args, cp) in calls.items())


def messages(value):
    # A JSON request envelope is accepted as a convenience. This contract checks
    # messages only, never model, system (Anthropic), tools or generation options.
    value = value.get("messages") if isinstance(value, dict) else value
    value = arr(value, "messages")
    require(bool(value), "messages", "EMPTY_HISTORY")
    return value


def normalize_openai(ms):
    out, seen = [], set()
    i = 0
    while i < len(ms):
        p = f"messages[{i}]"
        m = obj(ms[i], p)
        role = m.get("role")
        if role == "tool":
            raise Invalid(p, "ORPHAN_RESULT")
        require(role in ("system", "developer", "user", "assistant"), p, "UNSUPPORTED_ROLE")
        if "tool_calls" not in m:
            obj(m, p, ("role", "content", "name"))
            text = string(m.get("content"), p+".content")
            name = string(m["name"], p+".name", nonempty=True) if "name" in m else None
            out.append(Step("text", p, (role, name, text)))
            i += 1
            continue
        require(role == "assistant", p, "TOOL_CALL_ROLE")
        obj(m, p, ("role", "content", "name", "tool_calls"))
        text = m.get("content")
        require(text is None or isinstance(text, str), p+".content", "UNSUPPORTED_CONTENT")
        assistant_name = string(m["name"], p+".name", nonempty=True) if "name" in m else None
        raw = arr(m["tool_calls"], p+".tool_calls")
        require(bool(raw), p+".tool_calls", "EMPTY_BATCH")
        calls, results = {}, {}
        for j, c in enumerate(raw):
            cp = f"{p}.tool_calls[{j}]"
            c = obj(c, cp, ("id", "type", "function"))
            require(c.get("type") == "function", cp, "UNSUPPORTED_CALL_TYPE")
            f = obj(c.get("function"), cp+".function", ("name", "arguments"))
            record_call(calls, seen, identifier(c.get("id"), cp+".id"),
                        tool_name(f.get("name"), cp+".function.name"),
                        arguments(f.get("arguments"), cp+".function.arguments", encoded=True), cp)
        i += 1
        while i < len(ms) and isinstance(ms[i], dict) and ms[i].get("role") == "tool":
            rp = f"messages[{i}]"
            r = obj(ms[i], rp, ("role", "tool_call_id", "content"))
            record_result(calls, results, identifier(r.get("tool_call_id"), rp+".tool_call_id"),
                          string(r.get("content"), rp+".content"), rp)
            i += 1
        out.append(Step("batch", p, ((assistant_name, text), bind(calls, results, p), None)))
    return out


def text_blocks(content, p):
    if isinstance(content, str):
        return ("text", content)
    result = []
    for j, b in enumerate(arr(content, p)):
        bp = f"{p}[{j}]"
        b = obj(b, bp, ("type", "text"))
        require(b.get("type") == "text", bp, "UNSUPPORTED_CONTENT")
        result.append(string(b.get("text"), bp+".text"))
    return ("blocks", tuple(result))


def normalize_anthropic(ms):
    out, seen = [], set()
    i = 0
    while i < len(ms):
        p = f"messages[{i}]"
        m = obj(ms[i], p, ("role", "content"))
        role, content = m.get("role"), m.get("content")
        require(role in ("user", "assistant"), p, "UNSUPPORTED_ROLE")
        if isinstance(content, list) and any(isinstance(x, dict) and x.get("type") == "tool_result" for x in content):
            raise Invalid(p, "ORPHAN_RESULT")
        if not (isinstance(content, list) and any(isinstance(x, dict) and x.get("type") == "tool_use" for x in content)):
            out.append(Step("text", p, (role, text_blocks(content, p+".content"))))
            i += 1
            continue
        require(role == "assistant", p, "TOOL_CALL_ROLE")
        calls, results, prelude = {}, {}, []
        for j, raw in enumerate(content):
            cp = f"{p}.content[{j}]"
            c = obj(raw, cp)
            if c.get("type") == "text" and not calls:
                obj(c, cp, ("type", "text"))
                prelude.append(string(c.get("text"), cp+".text"))
            else:
                obj(c, cp, ("type", "id", "name", "input"))
                require(c.get("type") == "tool_use", cp, "UNSUPPORTED_BATCH_CONTENT")
                record_call(calls, seen, identifier(c.get("id"), cp+".id"),
                            tool_name(c.get("name"), cp+".name"), arguments(c.get("input"), cp+".input"), cp)
        i += 1
        require(i < len(ms), p, "INCOMPLETE_BATCH")
        rp = f"messages[{i}]"
        m = obj(ms[i], rp, ("role", "content"))
        require(m.get("role") == "user", rp, "INCOMPLETE_BATCH")
        after = []
        for j, raw in enumerate(arr(m.get("content"), rp+".content")):
            bp = f"{rp}.content[{j}]"
            r = obj(raw, bp)
            if r.get("type") == "text":
                obj(r, bp, ("type", "text"))
                after.append(string(r.get("text"), bp+".text"))
                continue
            obj(r, bp, ("type", "tool_use_id", "content", "is_error"))
            require(r.get("type") == "tool_result" and not after, bp, "UNSUPPORTED_RESULT_ORDER")
            is_error = r.get("is_error", False)
            require(type(is_error) is bool, bp+".is_error", "BOOLEAN_REQUIRED")
            # Omitted content and empty text are different. Do not infer either.
            val = text_blocks(r["content"], bp+".content") if "content" in r else ("absent",)
            record_result(calls, results, identifier(r.get("tool_use_id"), bp+".tool_use_id"),
                          (is_error, val), bp)
        out.append(Step("batch", p, (tuple(prelude), bind(calls, results, p), tuple(after))))
        i += 1
    return out


def normalize(value, fmt="openai"):
    """Return canonical message steps. Raises Invalid on unsupported input."""
    require(fmt in FORMATS, "format", "UNSUPPORTED_FORMAT")
    ms = messages(value)
    try:
        return normalize_openai(ms) if fmt == "openai" else normalize_anthropic(ms)
    except RecursionError:
        raise Invalid("messages", "NESTING_LIMIT") from None


def compare(before, after, fmt="openai"):
    """Return value-free diagnostics. Raises Invalid if either history is invalid."""
    a, b = normalize(before, fmt), normalize(after, fmt)
    differences = []
    for j in range(max(len(a), len(b))):
        if j >= len(a):
            differences.append(Diagnostic("EXTRA_STEP", f"steps[{j}]", b[j].path)); continue
        if j >= len(b):
            differences.append(Diagnostic("MISSING_STEP", a[j].path)); continue
        x, y = a[j], b[j]
        if x.kind != y.kind:
            differences.append(Diagnostic("STEP_KIND_CHANGED", x.path, y.path)); continue
        if x.kind == "text":
            if x.value != y.value:
                differences.append(Diagnostic("TEXT_CHANGED", x.path, y.path))
            continue
        xp, xc, xt = x.value
        yp, yc, yt = y.value
        if xp != yp or xt != yt:
            differences.append(Diagnostic("BATCH_TEXT_CHANGED", x.path, y.path))
        if len(xc) != len(yc):
            differences.append(Diagnostic("CALL_COUNT_CHANGED", x.path, y.path))
        for (xn, xa, xr, xcp, xrp), (yn, ya, yr, ycp, yrp) in zip(xc, yc):
            if xn != yn:
                differences.append(Diagnostic("TOOL_CHANGED", xcp, ycp, xn))
            if xa != ya:
                differences.append(Diagnostic("ARGUMENTS_CHANGED", xcp, ycp, xn))
            if xr != yr:
                differences.append(Diagnostic("BOUND_RESULT_CHANGED", xrp, yrp, xn))
    return differences


def load(path):
    try:
        with Path(path).open("rb") as f:
            raw = f.read(MAX_BYTES+1)
        require(len(raw) <= MAX_BYTES, "input", "FILE_TOO_LARGE")
        return strict_json(raw.decode("utf-8-sig"), "input")
    except (OSError, UnicodeError):
        raise Invalid("input", "READ_FAILED") from None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=VERSION)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("check", "compare"):
        p = sub.add_parser(command)
        p.add_argument("--format", choices=FORMATS, default="openai")
        p.add_argument("--json", action="store_true", help="machine-readable, no payload values")
        p.add_argument("baseline")
        if command == "compare":
            p.add_argument("candidate")
    args = parser.parse_args(argv)
    side = "baseline"
    try:
        baseline = load(args.baseline)
        a = normalize(baseline, args.format)
        diff = []
        if args.command == "compare":
            side = "candidate"
            candidate = load(args.candidate)
            normalize(candidate, args.format)
            diff = compare(baseline, candidate, args.format)
        status = "different" if diff else ("equivalent" if args.command == "compare" else "valid")
        result = {"status": status, "format": args.format, "baseline_steps": len(a),
                  "diagnostics": [d.__dict__ for d in diff]}
        code = 1 if diff else 0
    except Invalid as e:
        result = {"status": "invalid_or_unsupported", "side": side,
                  "diagnostics": [{"code": e.code, "path": e.path}]}
        code = 2
    if args.json:
        print(json.dumps(result, ensure_ascii=True))
    else:
        print(result["status"].upper() + (f" ({result['side']})" if "side" in result else ""))
        for d in result["diagnostics"]:
            print("  "+d["code"]+" at "+d["path"] +
                  (" → "+d["candidate_path"] if d.get("candidate_path") else "")+
                  (" [tool "+d["tool"]+"]" if d.get("tool") else ""))
    return code


if __name__ == "__main__":
    sys.exit(main())
