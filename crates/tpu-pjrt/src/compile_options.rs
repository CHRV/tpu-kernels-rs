//! Minimal `xla.CompileOptionsProto` encoder.
//!
//! PJRT takes compile options as a serialized protobuf. Only the few fields we
//! need are encoded by hand, which avoids a protobuf dependency. Field numbers
//! come from `xla/pjrt/proto/compile_options.proto` and `xla/xla.proto`.

/// Options passed to `PJRT_Client_Compile`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompileOptions {
    /// Number of replicas (data parallel copies) of the program.
    pub num_replicas: i64,
    /// Number of partitions (model parallel shards) of the program.
    pub num_partitions: i64,
    /// Device the program is compiled for, or -1 to let PJRT choose.
    pub device_ordinal: i64,
}

// CompileOptionsProto.executable_build_options.
const COMPILE_OPTIONS_EXECUTABLE_BUILD_OPTIONS: u32 = 3;
// ExecutableBuildOptionsProto fields.
const BUILD_OPTIONS_DEVICE_ORDINAL: u32 = 1;
const BUILD_OPTIONS_NUM_REPLICAS: u32 = 4;
const BUILD_OPTIONS_NUM_PARTITIONS: u32 = 5;

const WIRE_VARINT: u32 = 0;
const WIRE_LEN: u32 = 2;

impl CompileOptions {
    /// Options for a program running on one device.
    ///
    /// libtpu rejects empty options (`replica_count=0`), so replicas and
    /// partitions are always set explicitly.
    pub fn single_device() -> Self {
        Self { num_replicas: 1, num_partitions: 1, device_ordinal: -1 }
    }

    /// Options for the same program running on `devices` devices, one
    /// replica per device (SPMD). A kernel that talks to other devices
    /// addresses them by replica index.
    pub fn replicated(devices: i64) -> Self {
        Self { num_replicas: devices, num_partitions: 1, device_ordinal: -1 }
    }

    /// Serializes the options as a `CompileOptionsProto`.
    pub fn encode(&self) -> Vec<u8> {
        let mut build = Vec::new();
        put_varint_field(&mut build, BUILD_OPTIONS_DEVICE_ORDINAL, self.device_ordinal);
        put_varint_field(&mut build, BUILD_OPTIONS_NUM_REPLICAS, self.num_replicas);
        put_varint_field(&mut build, BUILD_OPTIONS_NUM_PARTITIONS, self.num_partitions);
        let mut out = Vec::new();
        put_len_field(&mut out, COMPILE_OPTIONS_EXECUTABLE_BUILD_OPTIONS, &build);
        out
    }
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self::single_device()
    }
}

fn put_varint(out: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        out.push((value as u8) | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

fn put_tag(out: &mut Vec<u8>, field: u32, wire_type: u32) {
    put_varint(out, u64::from((field << 3) | wire_type));
}

fn put_varint_field(out: &mut Vec<u8>, field: u32, value: i64) {
    put_tag(out, field, WIRE_VARINT);
    // Negative int64 values are encoded as their 64-bit two's complement.
    put_varint(out, value as u64);
}

fn put_len_field(out: &mut Vec<u8>, field: u32, bytes: &[u8]) {
    put_tag(out, field, WIRE_LEN);
    put_varint(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_device_encoding() {
        // Same fields as `xla_client.CompileOptions()` serializes for them,
        // see reference/pjrt/compile_options.pb.
        let expected: Vec<u8> = [
            &[0x1a, 0x0f, 0x08][..],
            &[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01],
            &[0x20, 0x01, 0x28, 0x01],
        ]
        .concat();
        assert_eq!(CompileOptions::single_device().encode(), expected);
    }

    #[test]
    fn replicated_encoding_sets_the_replica_count() {
        let single = CompileOptions::single_device().encode();
        let four = CompileOptions::replicated(4).encode();
        assert_eq!(single.len(), four.len());
        // Fields: device ordinal (10 bytes), then replicas (tag 0x20), then
        // partitions (tag 0x28).
        let replicas = four.iter().position(|&b| b == 0x20).map(|i| four[i + 1]);
        assert_eq!(replicas, Some(4));
        assert_eq!(single[..single.len() - 4], four[..four.len() - 4].to_vec()[..single.len() - 4]);
    }

    #[test]
    fn varint_multi_byte() {
        let mut out = Vec::new();
        put_varint(&mut out, 300);
        assert_eq!(out, [0xac, 0x02]);
    }
}
