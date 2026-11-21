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

//! The Rust metrics against the Python engine's (`tests/fixtures/`): the
//! relay's message format.
//
// Local change (no Python): upstream's other tests here wrote the
// multiprocess files and read them back with Python's `prometheus_client`
// (`tests/fixtures/generate.py --render`) to compare the exposition; they
// are removed: `the_multiprocess_files_read_back_as_the_python_exposition`,
// `decode_ready_wait_exports_duration_and_the_100ms_bucket`,
// `decode_slot_gauges_report_occupancy_and_release_without_changing_load`,
// `l3_snapshots_export_their_growth_once_and_keep_quarantine_visible`,
// `l3_current_namespace_blocking_changes_without_erasing_historical_quarantine`,
// `peer_prediction_error_pairs_samples_and_omits_missing_predictions`.
// `ts-control/tests/serving.rs` still reads the gauge files back (in Rust).

use std::path::{Path, PathBuf};

use ts_metrics::MetricEvent;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

#[test]
fn a_relay_message_is_the_python_event_array() {
    let event = MetricEvent {
        timestamp_ns: 1_700_000_000_123_456_789,
        metric: "tokenspeed:kv_transfer_timeouts_total".to_owned(),
        operation: "inc",
        value: 1.0,
        labels: vec![
            ("model_name".to_owned(), "m".to_owned()),
            ("app_key".to_owned(), String::new()),
            ("stage".to_owned(), "bootstrapping".to_owned()),
        ],
        weight: 1,
    };
    let expected = std::fs::read_to_string(fixtures().join("relay_event.hex")).unwrap();
    let encoded: String = event
        .encode()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    assert_eq!(encoded, expected.trim());
}
