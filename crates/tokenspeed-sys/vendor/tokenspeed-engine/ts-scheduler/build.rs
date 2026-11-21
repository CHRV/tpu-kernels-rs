// Copyright (c) 2026 LightSeek Foundation
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

//! Builds the cxx facade over the scheduler core. The core itself, its
//! headers and the headers that stand in for spdlog and OpenSSL come from
//! `tokenspeed-sys` (local change: upstream builds the core, its nanobind
//! module and nanobind with CMake, against a Python interpreter).

use std::path::PathBuf;

fn main() {
    cxx_build::CFG.include_prefix = "ts-scheduler";
    let csrc = PathBuf::from(
        std::env::var("DEP_TOKENSPEED_SCHEDULER_CSRC").expect("set by tokenspeed-sys"),
    );
    let shims = PathBuf::from(
        std::env::var("DEP_TOKENSPEED_SCHEDULER_SHIMS").expect("set by tokenspeed-sys"),
    );
    cxx_build::bridge("src/lib.rs")
        .file("cxx/facade.cc")
        .include(&csrc)
        .include(&shims)
        .warnings(false)
        .std("c++20")
        .compile("ts_scheduler_facade");
    for path in ["cxx", "src/lib.rs"] {
        println!("cargo:rerun-if-changed={path}");
    }
}
