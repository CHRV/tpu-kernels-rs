//! Serves a TPU core to Burn's remote backend, so that a Burn program built
//! with the `remote` device (Burn's own examples among them, unchanged) runs
//! its operations here. Autodiff stays on the client: the server receives the
//! forward and backward operations alike.
//!
//! Usage: `burn_server [--check] [PORT]` (default 3000). The server listens
//! on 127.0.0.1 only: Burn's WebSocket transport has no encryption, and
//! serves any client that reaches it. With `--check`, the
//! device is `TpuDevice::Check`, which needs no TPU; with
//! `BURN_TPU_CHECK_STAND_INS=1` it then prints each operation the backend
//! does not have yet, and the client runs on.

use burn_remote::server::{BackendServer, WebSocketTransport};
use burn_tpu::{Tpu, TpuDevice};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let check = std::env::args().any(|a| a == "--check");
    let port = match std::env::args().skip(1).find(|a| !a.starts_with("--")) {
        Some(port) => port.parse()?,
        None => 3000,
    };
    let device = if check { TpuDevice::Check(0) } else { TpuDevice::Tpu(0) };
    let listener = std::net::TcpListener::bind(("127.0.0.1", port))?;
    eprintln!("burn_server: {device:?} on ws://127.0.0.1:{port}");
    BackendServer::<Tpu>::new([device]).serve(WebSocketTransport::from_listener(listener))?;
    Ok(())
}
