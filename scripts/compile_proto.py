#!/usr/bin/env python3

#  This file is part of Leela Chess Zero.
#  Copyright (C) 2020 The LCZero Authors
#
#  Leela Chess is free software: you can redistribute it and/or modify
#  it under the terms of the GNU General Public License as published by
#  the Free Software Foundation, either version 3 of the License, or
#  (at your option) any later version.
#
#  Leela Chess is distributed in the hope that it will be useful,
#  but WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#  GNU General Public License for more details.
#
#  You should have received a copy of the GNU General Public License
#  along with Leela Chess.  If not, see <http://www.gnu.org/licenses/>.
#
#  Additional permission under GNU GPL version 3 section 7
#
#  If you modify this Program, or any covered work, by linking or
#  combining it with NVIDIA Corporation's libraries from the NVIDIA CUDA
#  Toolkit and the NVIDIA CUDA Deep Neural Network library (or a
#  modified version of those libraries), containing parts covered by the
#  terms of the respective license agreement, the licensors of this
#  Program grant you additional permission to convey the resulting work.

from __future__ import annotations

import argparse
import contextlib
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, NoReturn, TextIO


# --- Scalar & wire-type metadata -------------------------------------------


@dataclass(frozen=True)
class ScalarInfo:
    cpp_type: str
    wire_type: int
    is_float: bool = False
    is_zigzag: bool = False
    is_bytes: bool = False

    @property
    def var_type(self) -> str:
        return "std::string" if self.is_bytes else self.cpp_type


SCALARS: dict[str, ScalarInfo] = {
    "int32": ScalarInfo("std::int32_t", 0),
    "int64": ScalarInfo("std::int64_t", 0),
    "uint32": ScalarInfo("std::uint32_t", 0),
    "uint64": ScalarInfo("std::uint64_t", 0),
    "sint32": ScalarInfo("std::uint32_t", 0, is_zigzag=True),
    "sint64": ScalarInfo("std::uint64_t", 0, is_zigzag=True),
    "bool": ScalarInfo("bool", 0),
    "fixed64": ScalarInfo("std::uint64_t", 1),
    "sfixed64": ScalarInfo("std::int64_t", 1),
    "double": ScalarInfo("double", 1, is_float=True),
    "fixed32": ScalarInfo("std::uint32_t", 5),
    "sfixed32": ScalarInfo("std::int32_t", 5),
    "float": ScalarInfo("float", 5, is_float=True),
    "string": ScalarInfo("std::string_view", 2, is_bytes=True),
    "bytes": ScalarInfo("std::string_view", 2, is_bytes=True),
}

WIRE_TYPES: dict[int, tuple[str, str, str]] = {
    0: ("SetVarInt", "AppendVarInt", "std::uint64_t"),
    1: ("SetInt64", "AppendInt64", "std::uint64_t"),
    2: ("SetString", "AppendString", "std::string_view"),
    5: ("SetInt32", "AppendInt32", "std::uint32_t"),
}

FIELD_LABELS = frozenset({"optional", "required", "repeated"})
MAX_FIELD_NUMBER = 536870911


# --- Lexer -----------------------------------------------------------------

TOKEN_RE = re.compile(
    r"(?P<SKIP>/\*.*?\*/|//[^\n]*|\s+)"
    r'|(?P<STRING>"(?:[^"\\]|\\.)*")'
    r"|(?P<FLOAT>[-+]?(?:\d*\.\d+(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+))"
    r"|(?P<INT>[-+]?\d+)"
    r"|(?P<IDENT>[A-Za-z_]\w*)"
    r"|(?P<SYM>[=;{}.,\[\]])"
    r"|(?P<MISMATCH>.)",
    re.DOTALL,
)


@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    pos: int


class Lexer:
    def __init__(self, text: str, filename: str = "<input>") -> None:
        self.text, self.filename, self._idx = text, filename, 0
        self._tokens: list[Token] = []
        for m in TOKEN_RE.finditer(text):
            kind = m.lastgroup or ""
            if kind == "SKIP":
                continue
            if kind == "MISMATCH":
                self.error(f"Unparseable token [{text[m.start():m.start() + 10]}...]", m.start())
            val = m.group()
            self._tokens.append(Token(val if kind == "SYM" else kind, val, m.start()))
        self._tokens.append(Token("EOF", "", len(text)))

    def peek(self) -> Token:
        return self._tokens[self._idx]

    def consume(self, kind: str, value: str | None = None) -> Token:
        tok = self._tokens[self._idx]
        if tok.kind != kind or (value is not None and tok.value != value):
            expected = value if value is not None else kind
            self.error(f"Expected [{expected}], got [{tok.kind}] ({tok.value!r})", tok.pos)
        self._idx += 1
        return tok

    def match(self, kind: str, value: str | None = None) -> bool:
        tok = self.peek()
        if tok.kind == kind and (value is None or tok.value == value):
            self._idx += 1
            return True
        return False

    def error(self, msg: str, pos: int | None = None) -> NoReturn:
        offset = self.peek().pos if pos is None else pos
        line = self.text.count("\n", 0, offset) + 1
        start = self.text.rfind("\n", 0, offset) + 1
        end = self.text.find("\n", start)
        col = offset - start
        src = self.text[start : len(self.text) if end == -1 else end]
        sys.stderr.write(f"{self.filename}:{line}:{col}: {msg}:\n{src}\n{' ' * col}^^^\n")
        raise ValueError(f"Parse error in {self.filename}: {msg} at line {line} column {col}.")


# --- AST -------------------------------------------------------------------


@dataclass
class EnumDef:
    name: str
    values: list[tuple[str, int]]
    full_name: str = ""
    package: tuple[str, ...] = ()


@dataclass
class FieldDef:
    label: str
    type_name: str
    name: str
    number: int
    default: str | None = None
    scalar: ScalarInfo | None = None
    resolved: MessageDef | EnumDef | None = None

    @property
    def is_message(self) -> bool:
        return isinstance(self.resolved, MessageDef)

    @property
    def is_enum(self) -> bool:
        return isinstance(self.resolved, EnumDef)

    @property
    def wire_type(self) -> int:
        return self.scalar.wire_type if self.scalar is not None else (0 if self.is_enum else 2)


@dataclass
class MessageDef:
    name: str
    fields: list[FieldDef] = field(default_factory=list)
    messages: list[MessageDef] = field(default_factory=list)
    enums: list[EnumDef] = field(default_factory=list)
    reserved_nums: list[int | range] = field(default_factory=list)
    reserved_names: set[str] = field(default_factory=set)
    full_name: str = ""
    package: tuple[str, ...] = ()


@dataclass
class ProtoFile:
    path: Path
    package: tuple[str, ...] = ()
    imports: list[str] = field(default_factory=list)
    messages: list[MessageDef] = field(default_factory=list)
    enums: list[EnumDef] = field(default_factory=list)
    imported_files: list[ProtoFile] = field(default_factory=list)


# --- Parser ----------------------------------------------------------------


class Parser:
    def __init__(self, lex: Lexer) -> None:
        self.lex = lex

    def parse_file(self, path: Path) -> ProtoFile:
        proto, has_pkg = ProtoFile(path=path), False
        while self.lex.peek().kind != "EOF":
            tok = self.lex.peek()
            if tok.kind != "IDENT":
                self.lex.error("Expected top-level declaration")
            if tok.value == "syntax":
                self.lex.consume("IDENT", "syntax")
                self.lex.consume("=")
                if (ver := self.lex.consume("STRING").value[1:-1]) != "proto2":
                    self.lex.error(f"Unsupported syntax {ver!r}; only 'proto2' is supported")
                self.lex.consume(";")
            elif tok.value == "package":
                self.lex.consume("IDENT", "package")
                if has_pkg:
                    self.lex.error("Package was already defined")
                proto.package, has_pkg = tuple(self._ident_path()), True
                self.lex.consume(";")
            elif tok.value == "import":
                self.lex.consume("IDENT", "import")
                if self.lex.peek().kind == "IDENT" and self.lex.peek().value in ("public", "weak"):
                    self.lex.consume("IDENT")
                proto.imports.append(self.lex.consume("STRING").value[1:-1])
                self.lex.consume(";")
            elif tok.value == "message":
                proto.messages.append(self._message())
            elif tok.value == "enum":
                proto.enums.append(self._enum())
            else:
                self.lex.error(f"Unexpected top-level keyword [{tok.value}]")
        return proto

    def _ident_path(self) -> list[str]:
        parts = [self.lex.consume("IDENT").value]
        while self.lex.match("."):
            parts.append(self.lex.consume("IDENT").value)
        return parts

    def _enum(self) -> EnumDef:
        self.lex.consume("IDENT", "enum")
        name = self.lex.consume("IDENT").value
        self.lex.consume("{")
        values: list[tuple[str, int]] = []
        while not self.lex.match("}"):
            key = self.lex.consume("IDENT").value
            self.lex.consume("=")
            values.append((key, int(self.lex.consume("INT").value)))
            self.lex.consume(";")
        return EnumDef(name=name, values=values)

    def _message(self) -> MessageDef:
        self.lex.consume("IDENT", "message")
        msg = MessageDef(name=self.lex.consume("IDENT").value)
        self.lex.consume("{")
        while not self.lex.match("}"):
            tok = self.lex.peek()
            if tok.kind != "IDENT":
                self.lex.error("Expected field, nested type, or reserved")
            if tok.value == "message":
                msg.messages.append(self._message())
            elif tok.value == "enum":
                msg.enums.append(self._enum())
            elif tok.value == "reserved":
                self._reserved(msg)
            elif tok.value in FIELD_LABELS:
                msg.fields.append(self._field())
            else:
                self.lex.error(f"Expected field or type, got [{tok.value}]")
        for f in msg.fields:
            for r in msg.reserved_nums:
                if (isinstance(r, int) and f.number == r) or (
                    isinstance(r, range) and f.number in r
                ):
                    raise ValueError(f"Field number [{f.number}] is reserved in {msg.name}.")
            if f.name in msg.reserved_names:
                raise ValueError(f"Field name [{f.name}] is reserved in {msg.name}.")
        return msg

    def _field(self) -> FieldDef:
        label = self.lex.consume("IDENT").value
        type_name = ("." if self.lex.match(".") else "") + ".".join(self._ident_path())
        name = self.lex.consume("IDENT").value
        self.lex.consume("=")
        number = int(self.lex.consume("INT").value)
        default: str | None = None
        if self.lex.match("["):
            while True:
                if (key := self.lex.consume("IDENT").value) != "default":
                    self.lex.error(f"Unknown attribute [{key}]")
                self.lex.consume("=")
                tok = self.lex.peek()
                if tok.kind not in ("STRING", "FLOAT", "INT", "IDENT"):
                    self.lex.error("Expected literal as default value")
                default = self.lex.consume(tok.kind).value
                if self.lex.match("]"):
                    break
                self.lex.consume(",")
        self.lex.consume(";")
        return FieldDef(label=label, type_name=type_name, name=name, number=number, default=default)

    def _reserved(self, msg: MessageDef) -> None:
        self.lex.consume("IDENT", "reserved")
        while True:
            tok = self.lex.peek()
            if tok.kind == "INT":
                start = int(self.lex.consume("INT").value)
                if self.lex.match("IDENT", "to"):
                    end = (
                        MAX_FIELD_NUMBER
                        if self.lex.match("IDENT", "max")
                        else int(self.lex.consume("INT").value)
                    )
                    msg.reserved_nums.append(range(start, end + 1))
                else:
                    msg.reserved_nums.append(start)
            elif tok.kind in ("STRING", "IDENT"):
                raw = self.lex.consume(tok.kind).value
                msg.reserved_names.add(raw[1:-1] if tok.kind == "STRING" else raw)
            else:
                self.lex.error("Expected number or identifier in reserved")
            if self.lex.match(";"):
                return
            self.lex.consume(",")


# --- Loader, Resolver & Topological Sort -----------------------------------


def load_proto(
    path: Path,
    proto_path: Path,
    cache: dict[Path, ProtoFile] | None = None,
    loading: list[Path] | None = None,
) -> ProtoFile:
    cache, loading = ({} if cache is None else cache), ([] if loading is None else loading)
    resolved = path.resolve()
    if resolved in loading:
        cycle = " -> ".join(str(p) for p in [*loading[loading.index(resolved) :], resolved])
        raise ValueError(f"Circular import detected: {cycle}")
    if resolved in cache:
        return cache[resolved]
    if not resolved.is_file():
        raise FileNotFoundError(f"Proto file not found: {path}")

    loading.append(resolved)
    try:
        proto = Parser(Lexer(resolved.read_text(encoding="utf-8"), str(path))).parse_file(resolved)
        for imp in proto.imports:
            imp_path = proto_path / imp
            if not imp_path.is_file():
                raise FileNotFoundError(
                    f"Imported proto file not found: {imp!r} (searched {imp_path})"
                )
            proto.imported_files.append(load_proto(imp_path, proto_path, cache, loading))
    finally:
        loading.pop()
    cache[resolved] = proto
    return proto


def resolve_symbols(root: ProtoFile) -> None:
    symbols: dict[tuple[str, ...], MessageDef | EnumDef] = {}
    seen: set[Path] = set()

    def reg_msg(msg: MessageDef, pkg: tuple[str, ...], prefix: tuple[str, ...]) -> None:
        msg.package, msg.full_name = pkg, "_".join((*prefix, msg.name))
        scope = (*pkg, *prefix, msg.name)
        symbols[scope] = msg
        for enum in msg.enums:
            enum.package, enum.full_name = pkg, "_".join((*prefix, msg.name, enum.name))
            symbols[(*scope, enum.name)] = enum
        for sub in msg.messages:
            reg_msg(sub, pkg, (*prefix, msg.name))

    def reg_file(pf: ProtoFile) -> None:
        if pf.path in seen:
            return
        seen.add(pf.path)
        for imp in pf.imported_files:
            reg_file(imp)
        for enum in pf.enums:
            enum.package, enum.full_name = pf.package, enum.name
            symbols[(*pf.package, enum.name)] = enum
        for msg in pf.messages:
            reg_msg(msg, pf.package, ())

    def lookup(type_name: str, scope: tuple[str, ...]) -> MessageDef | EnumDef:
        if type_name.startswith("."):
            if (key := tuple(type_name[1:].split("."))) in symbols:
                return symbols[key]
        else:
            parts = tuple(type_name.split("."))
            for i in range(len(scope), -1, -1):
                if (cand := (*scope[:i], *parts)) in symbols:
                    return symbols[cand]
        raise ValueError(f"Cannot find type: {type_name}")

    def resolve_msg(msg: MessageDef, scope: tuple[str, ...]) -> None:
        msg_scope = (*scope, msg.name)
        for sub in msg.messages:
            resolve_msg(sub, msg_scope)
        for f in msg.fields:
            if f.type_name in SCALARS:
                f.scalar = SCALARS[f.type_name]
            else:
                f.resolved = lookup(f.type_name, msg_scope)

    reg_file(root)
    for msg in root.messages:
        resolve_msg(msg, root.package)


def iter_messages(msgs: list[MessageDef], postorder: bool = False) -> Iterator[MessageDef]:
    for m in msgs:
        if not postorder:
            yield m
        yield from iter_messages(m.messages, postorder)
        if postorder:
            yield m


def topo_sort_messages(root: ProtoFile) -> list[MessageDef]:
    local = list(iter_messages(root.messages, postorder=True))
    local_ids = {id(m) for m in local}
    state: dict[int, int] = {}
    stack: list[MessageDef] = []
    ordered: list[MessageDef] = []

    def visit(msg: MessageDef) -> None:
        mid = id(msg)
        if state.get(mid) == 2:
            return
        if state.get(mid) == 1:
            idx = next(i for i, m in enumerate(stack) if id(m) == mid)
            cycle = " -> ".join(m.full_name for m in [*stack[idx:], msg])
            raise ValueError(f"Circular value-type message dependency: {cycle}")
        state[mid] = 1
        stack.append(msg)
        for f in msg.fields:
            if (
                f.label != "repeated"
                and isinstance(f.resolved, MessageDef)
                and id(f.resolved) in local_ids
            ):
                visit(f.resolved)
        stack.pop()
        state[mid] = 2
        ordered.append(msg)

    for m in local:
        visit(m)
    return ordered


# --- C++ Code Generator ----------------------------------------------------


class Writer:
    def __init__(self, out: TextIO) -> None:
        self._out, self._indent = out, 0

    def line(self, *texts: str) -> None:
        for text in texts or ("",):
            self._out.write(f"{' ' * self._indent}{text}\n" if text else "\n")

    @contextlib.contextmanager
    def block(self, header: str = "", footer: str = "}") -> Iterator[None]:
        if header:
            self.line(header)
        self._indent += 2
        try:
            yield
        finally:
            self._indent -= 2
            if footer:
                self.line(footer)


class CppGenerator:
    def __init__(self, proto: ProtoFile, w: Writer) -> None:
        self.proto, self.w = proto, w

    @staticmethod
    def _shadowed_names(msg: MessageDef) -> set[str]:
        names = {sub.name for sub in msg.messages} | {e.name for e in msg.enums}
        names.update(k for e in msg.enums for k, _ in e.values)
        return names

    def _cpp_type(self, f: FieldDef, msg: MessageDef) -> str:
        if f.scalar is not None:
            return f.scalar.cpp_type
        assert f.resolved is not None
        if f.resolved.package == self.proto.package and f.resolved.full_name not in self._shadowed_names(msg):
            return f.resolved.full_name
        prefix = f"::{'::'.join(f.resolved.package)}" if f.resolved.package else ""
        return f"{prefix}::{f.resolved.full_name}"

    def _var_type(self, f: FieldDef, msg: MessageDef) -> str:
        return f.scalar.var_type if f.scalar is not None else self._cpp_type(f, msg)

    def _default_expr(self, f: FieldDef, msg: MessageDef) -> str | None:
        if f.default is None:
            return None
        return f"{self._cpp_type(f, msg)}_{f.default}" if f.is_enum else f.default

    def generate(self) -> None:
        w = self.w
        w.line(
            "// This file is AUTOGENERATED, do not edit.",
            "#pragma once",
            '#include "utils/protomessage.h"',
        )
        for imp in self.proto.imports:
            w.line(f'#include "{os.path.splitext(imp)[0]}.pb.h"')
        for ns in self.proto.package:
            w.line(f"namespace {ns} {{")
        w.line("", "// Forward declarations.")
        for msg in iter_messages(self.proto.messages):
            w.line(f"class {msg.full_name};")
        all_enums = [*self.proto.enums]
        for msg in iter_messages(self.proto.messages):
            all_enums.extend(msg.enums)
        for enum in all_enums:
            self._emit_enum(enum)

        ordered = topo_sort_messages(self.proto)
        w.line("", "// Class declarations.")
        for msg in ordered:
            self._emit_class(msg)
        w.line("", "// Function definitions.")
        for msg in ordered:
            self._emit_defs(msg)
        for ns in reversed(self.proto.package):
            w.line(f"}}  // namespace {ns}")

    def _emit_enum(self, enum: EnumDef) -> None:
        w, fn = self.w, enum.full_name
        with w.block(f"enum {fn} : int {{", "};"):
            for k, v in enum.values:
                w.line(f"{fn}_{k} = {v},")
        with w.block(f"inline std::string {fn}_Name({fn} val) {{"):
            with w.block("switch (val) {", "};"):
                for k, _ in enum.values:
                    w.line(f"case {fn}_{k}:", f'  return "{k}";')
            w.line(f'return "{enum.name}(" + std::to_string(val) + ")";')

    def _emit_class(self, msg: MessageDef) -> None:
        w = self.w
        w.line(f"class {msg.full_name} final : public lczero::ProtoMessage {{", " public:")
        with w.block(footer=""):
            for sub in msg.messages:
                w.line(f"using {sub.name} = {sub.full_name};")
            for enum in msg.enums:
                w.line(f"using {enum.name} = {enum.full_name};")
                for k, _ in enum.values:
                    w.line(f"static constexpr {enum.name} {k} =", f"    {enum.full_name}_{k};")
                arr_hdr = (
                    f"static constexpr std::array<{enum.name},{len(enum.values)}> "
                    f"{enum.name}_AllValues = {{"
                )
                with w.block(arr_hdr, "};"):
                    for k, _ in enum.values:
                        w.line(f"{k},")
                with w.block(f"static std::string {enum.name}_Name({enum.name} val) {{"):
                    w.line(f"return {enum.full_name}_Name(val);")
            for f in msg.fields:
                w.line()
                self._emit_field_decls(msg, f)
            w.line(
                "",
                "std::string OutputAsString() const final;",
                "std::string OutputAsJson() const final;",
                "void Clear() final;",
            )

        w.line("", " private:")
        with w.block(footer=""):
            for wire_id in self._by_wire(msg):
                setter, _, wtype = WIRE_TYPES[wire_id]
                w.line(f"void {setter}(int field_id, {wtype} val) final;")
            w.line()
            for f in msg.fields:
                vt = self._var_type(f, msg)
                if f.label == "repeated":
                    w.line(f"std::vector<{vt}> {f.name}_;")
                else:
                    init = self._default_expr(f, msg) or ""
                    w.line(f"bool has_{f.name}_{{}};", f"{vt} {f.name}_{{{init}}};")
        w.line("};", "")

    def _emit_field_decls(self, msg: MessageDef, f: FieldDef) -> None:
        w, ct, vt, n = self.w, self._cpp_type(f, msg), self._var_type(f, msg), f.name
        if f.label == "repeated":
            w.line(f"{ct}* add_{n}();" if f.is_message else f"void add_{n}({ct} val);")
            w.line(f"const std::vector<{vt}>& {n}() const;")
            w.line(f"std::vector<{vt}>* mutable_{n}();")
            if f.is_message:
                w.line(f"const {ct}& {n}(size_t idx) const;", f"{ct}* mutable_{n}(size_t idx);")
            else:
                w.line(f"{ct} {n}(size_t idx) const;")
            w.line(f"size_t {n}_size() const;")
        else:
            w.line(f"bool has_{n}() const;")
            if f.is_message:
                w.line(f"const {ct}& {n}() const;")
            if f.is_message or (f.scalar is not None and f.scalar.is_bytes):
                w.line(f"{vt}* mutable_{n}();")
            if not f.is_message:
                w.line(f"{ct} {n}() const;", f"void set_{n}({ct} val);")

    def _emit_defs(self, msg: MessageDef) -> None:
        w, cls = self.w, msg.full_name
        with w.block(f"inline std::string {cls}::OutputAsString() const {{"):
            w.line("std::string out;")
            for f in sorted(msg.fields, key=lambda x: x.number):
                _, appender, wtype = WIRE_TYPES[f.wire_type]
                if f.label == "repeated":
                    prefix, expr = f"for (const auto& x : {f.name}_)", "x"
                else:
                    prefix, expr = f"if (has_{f.name}_)", f"{f.name}_"
                if f.is_message:
                    expr = f"{expr}.OutputAsString()"
                elif f.scalar and f.scalar.is_float:
                    expr = f"bit_cast<{wtype}>({expr})"
                w.line(f"{prefix} {appender}({f.number}, {expr}, &out);")
            w.line("return out;")

        with w.block(f"inline std::string {cls}::OutputAsJson() const {{"):
            if msg.fields:
                w.line("bool first = true;")
            w.line('std::string out = "{";')
            for f in msg.fields:
                if f.label == "repeated" and f.is_enum:
                    with w.block(f"if (!{f.name}_.empty()) {{"):
                        w.line(
                            "std::vector<std::string> vals;",
                            f"vals.reserve({f.name}_.size());",
                            f"for (const auto& x : {f.name}_) vals.push_back({self._cpp_type(f, msg)}_Name(x));",
                            f'AppendJsonRepeatedField("{f.name}", vals, &first, &out);',
                        )
                elif f.label == "repeated":
                    w.line(f'if (!{f.name}_.empty()) AppendJsonRepeatedField("{f.name}", {f.name}_, &first, &out);')
                else:
                    val = f"{self._cpp_type(f, msg)}_Name({f.name}_)" if f.is_enum else f"{f.name}_"
                    w.line(f'if (has_{f.name}_) AppendJsonField("{f.name}", {val}, &first, &out);')
            w.line('out += "}";', "return out;")

        with w.block(f"inline void {cls}::Clear() {{"):
            for f in msg.fields:
                if f.label == "repeated":
                    w.line(f"{f.name}_.clear();")
                else:
                    default_val = self._default_expr(f, msg)
                    w.line(f"has_{f.name}_ = false;", f"{f.name}_ = {default_val if default_val is not None else '{}'};")

        for wire_id, fields in self._by_wire(msg).items():
            setter, _, wtype = WIRE_TYPES[wire_id]
            with w.block(f"inline void {cls}::{setter}(int field_id, {wtype} val) {{"):
                with w.block("switch (field_id) {"):
                    for f in fields:
                        w.line(f"case {f.number}: {self._parse_expr(msg, f)}; break;")

        for f in msg.fields:
            self._emit_field_defs(msg, f)

    def _parse_expr(self, msg: MessageDef, f: FieldDef) -> str:
        if f.is_message:
            return f"{'add' if f.label == 'repeated' else 'mutable'}_{f.name}()->MergeFromString(val)"
        ct = self._cpp_type(f, msg)
        if f.scalar and f.scalar.is_bytes:
            val = "val"
        elif f.scalar and f.scalar.is_float:
            val = f"bit_cast<{ct}>(val)"
        elif f.scalar and f.scalar.is_zigzag:
            val = f"static_cast<{ct}>(UnZigZag(val))"
        else:
            val = f"static_cast<{ct}>(val)"
        return f"{f.name}_.emplace_back({val})" if f.label == "repeated" else f"set_{f.name}({val})"

    def _emit_field_defs(self, msg: MessageDef, f: FieldDef) -> None:
        w, cls, ct, vt, n = self.w, msg.full_name, self._cpp_type(f, msg), self._var_type(f, msg), f.name
        if f.label == "repeated":
            if f.is_message:
                w.line(f"inline {ct}* {cls}::add_{n}() {{ return &{n}_.emplace_back(); }}")
            else:
                w.line(f"inline void {cls}::add_{n}({ct} val) {{ {n}_.emplace_back(val); }}")
            w.line(
                f"inline const std::vector<{vt}>& {cls}::{n}() const {{ return {n}_; }}",
                f"inline std::vector<{vt}>* {cls}::mutable_{n}() {{ return &{n}_; }}",
            )
            if f.is_message:
                w.line(
                    f"inline const {ct}& {cls}::{n}(size_t idx) const {{ return {n}_[idx]; }}",
                    f"inline {ct}* {cls}::mutable_{n}(size_t idx) {{ return &{n}_[idx]; }}",
                )
            else:
                w.line(f"inline {ct} {cls}::{n}(size_t idx) const {{ return {n}_[idx]; }}")
            w.line(f"inline size_t {cls}::{n}_size() const {{ return {n}_.size(); }}")
        else:
            w.line(f"inline bool {cls}::has_{n}() const {{ return has_{n}_; }}")
            if f.is_message:
                w.line(f"inline const {ct}& {cls}::{n}() const {{ return {n}_; }}")
            if f.is_message or (f.scalar and f.scalar.is_bytes):
                with w.block(f"inline {vt}* {cls}::mutable_{n}() {{"):
                    w.line(f"has_{n}_ = true;", f"return &{n}_;")
            if not f.is_message:
                w.line(f"inline {ct} {cls}::{n}() const {{ return {n}_; }}")
                with w.block(f"inline void {cls}::set_{n}({ct} val) {{"):
                    w.line(f"has_{n}_ = true;", f"{n}_ = val;")

    @staticmethod
    def _by_wire(msg: MessageDef) -> dict[int, list[FieldDef]]:
        grouped: dict[int, list[FieldDef]] = {}
        for f in msg.fields:
            grouped.setdefault(f.wire_type, []).append(f)
        return grouped


# --- CLI -------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compile protobuf files.")
    parser.add_argument("input", type=str)
    parser.add_argument("--proto_path", type=str, default=None)
    parser.add_argument("--cpp_out", type=str, default=".")
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    proto_path = Path(args.proto_path) if args.proto_path is not None else input_path.parent
    rel_path = os.path.relpath(input_path, proto_path)
    dest_path = Path(args.cpp_out) / (os.path.splitext(rel_path)[0] + ".pb.h")
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    proto = load_proto(input_path, proto_path)
    resolve_symbols(proto)
    with dest_path.open("w", encoding="utf-8") as out:
        CppGenerator(proto, Writer(out)).generate()


if __name__ == "__main__":
    main()
