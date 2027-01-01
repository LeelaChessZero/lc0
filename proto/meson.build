# This file is part of Leela Chess Zero.
# Copyright (C) 2026 The LCZero Authors
#
# Leela Chess is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# Leela Chess is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with Leela Chess.  If not, see <http://www.gnu.org/licenses/>.

cmd = [find_program('../scripts/compile_proto.py'),
    '--proto_path=' + meson.current_source_dir(),
    '--cpp_out=' + meson.current_build_dir(),
    '@INPUT@']

hlo_pb = custom_target('hlo_proto',
  input: 'hlo.proto',
  output: 'hlo.pb.h',
  command: cmd)

lc0ex_pb = custom_target('lc0ex_proto',
  input: 'lc0ex.proto',
  output: 'lc0ex.pb.h',
  command: cmd)

lc0ex_metadata_pb = custom_target('lc0ex_metadata_proto',
  input: 'lc0ex_metadata.proto',
  output: 'lc0ex_metadata.pb.h',
  command: cmd)

net_pb = custom_target('net_proto',
  input: 'net.proto',
  output: 'net.pb.h',
  command: cmd)

onnx_pb = custom_target('onnx_proto',
  input: 'onnx.proto',
  output: 'onnx.pb.h',
  command: cmd)

