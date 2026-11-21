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

//! Everything an executor starts from, as the data plane resolves it at
//! startup (`cache/l3/config.py`'s `L3Settings`): the limits, the namespace,
//! the Host pool and the store.

use std::path::PathBuf;

use ts_mooncake::store::StoreSetup;

use crate::{
    executor::{monotonic_clock, Executor, ExecutorConfig, Namespace},
    layout::HostLayout,
    mooncake::MooncakeStore,
    store::{process_memory_store, HostBuffer, Store},
};

/// The store an executor runs against.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StoreSettings {
    /// The process's in-memory store (`--kvstore-storage-backend memory`),
    /// shared by its executors.
    Memory,
    /// The Mooncake store, through `library`.
    Mooncake {
        /// `libmooncake_store.so`.
        library: PathBuf,
        /// How the client connects.
        setup: StoreSetup,
    },
}

/// One rank's L3 tier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Settings {
    /// The limits and the workers.
    pub config: ExecutorConfig,
    /// What objects are named in.
    pub namespace: Namespace,
    /// The weight version the namespace starts at.
    pub weight_version: String,
    /// The Host pool's bytes.
    pub host: HostBuffer,
    /// Its geometry and this rank's place among the owners.
    pub layout: HostLayout,
    /// The store.
    pub store: StoreSettings,
}

impl Settings {
    /// Connect the store and start the workers.
    pub fn start(&self) -> Result<Executor, ts_mooncake::Error> {
        let store: Box<dyn Store> = match &self.store {
            StoreSettings::Memory => Box::new(process_memory_store()),
            StoreSettings::Mooncake { library, setup } => {
                Box::new(MooncakeStore::connect(library, setup, self.host)?)
            }
        };
        Ok(Executor::start(
            store,
            self.host,
            self.layout.clone(),
            self.namespace.clone(),
            &self.weight_version,
            self.config,
            monotonic_clock(),
        ))
    }
}
