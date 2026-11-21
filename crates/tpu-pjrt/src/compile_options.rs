//! Minimal `xla.CompileOptionsProto` encoder.
//!
//! PJRT takes compile options as a serialized protobuf. Only the few fields we
//! need are encoded by hand, which avoids a protobuf dependency. Field numbers
//! come from `xla/pjrt/proto/compile_options.proto` and `xla/xla.proto`.

use std::collections::BTreeMap;

/// The value of an XLA option override (`xla.OptionOverrideProto`): the
/// type must be the option's.
#[derive(Clone, Debug)]
pub enum OptionOverride {
    /// A string option (also enums, by name).
    String(String),
    /// A boolean option.
    Bool(bool),
    /// An integer option.
    Int(i64),
    /// A floating-point option.
    Double(f64),
}

impl PartialEq for OptionOverride {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::String(a), Self::String(b)) => a == b,
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::Int(a), Self::Int(b)) => a == b,
            // Bitwise, so that equal options encode to equal bytes.
            (Self::Double(a), Self::Double(b)) => a.to_bits() == b.to_bits(),
            _ => false,
        }
    }
}

impl Eq for OptionOverride {}

/// Options passed to `PJRT_Client_Compile`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompileOptions {
    /// Number of replicas (data parallel copies) of the program.
    pub num_replicas: i64,
    /// Number of partitions (model parallel shards) of the program.
    pub num_partitions: i64,
    /// Device the program is compiled for, or -1 to let PJRT choose.
    pub device_ordinal: i64,
    /// The id of the device of each replica ([`crate::Device::id`]), or
    /// `None` for PJRT's default assignment.
    pub device_assignment: Option<Vec<i64>>,
    /// XLA options to override for this compilation
    /// (`CompileOptionsProto.env_option_overrides`, as torch_tpu sets
    /// `xla_tpu_autofdo = false`), by name. None by default.
    pub env_option_overrides: BTreeMap<String, OptionOverride>,
}

// CompileOptionsProto.executable_build_options and env_option_overrides
// (map<string, OptionOverrideProto>: entries of key 1 and value 2).
const COMPILE_OPTIONS_EXECUTABLE_BUILD_OPTIONS: u32 = 3;
const COMPILE_OPTIONS_ENV_OPTION_OVERRIDES: u32 = 7;
const MAP_KEY: u32 = 1;
const MAP_VALUE: u32 = 2;
// OptionOverrideProto's oneof.
const OVERRIDE_STRING: u32 = 1;
const OVERRIDE_BOOL: u32 = 2;
const OVERRIDE_INT: u32 = 3;
const OVERRIDE_DOUBLE: u32 = 4;
// ExecutableBuildOptionsProto fields.
const BUILD_OPTIONS_DEVICE_ORDINAL: u32 = 1;
const BUILD_OPTIONS_NUM_REPLICAS: u32 = 4;
const BUILD_OPTIONS_NUM_PARTITIONS: u32 = 5;
const BUILD_OPTIONS_DEVICE_ASSIGNMENT: u32 = 9;
// xla.DeviceAssignmentProto fields, and ComputationDevice's.
const ASSIGNMENT_REPLICA_COUNT: u32 = 1;
const ASSIGNMENT_COMPUTATION_COUNT: u32 = 2;
const ASSIGNMENT_COMPUTATION_DEVICES: u32 = 3;
const COMPUTATION_REPLICA_DEVICE_IDS: u32 = 1;

const WIRE_VARINT: u32 = 0;
const WIRE_I64: u32 = 1;
const WIRE_LEN: u32 = 2;

impl CompileOptions {
    /// Options for a program running on one device.
    ///
    /// libtpu rejects empty options (`replica_count=0`), so replicas and
    /// partitions are always set explicitly.
    pub fn single_device() -> Self {
        Self::replicated(1)
    }

    /// Options for the same program running on `devices` devices, one
    /// replica per device (SPMD). A kernel that talks to other devices
    /// addresses them by replica index.
    pub fn replicated(devices: i64) -> Self {
        Self {
            num_replicas: devices,
            num_partitions: 1,
            device_ordinal: -1,
            device_assignment: None,
            env_option_overrides: BTreeMap::new(),
        }
    }

    /// Options for one replica per device of `ids` (device ids, see
    /// [`crate::Device::id`]): replica `r` runs on device `ids[r]`.
    pub fn on_devices(ids: &[i64]) -> Self {
        Self {
            num_replicas: ids.len() as i64,
            num_partitions: 1,
            device_ordinal: -1,
            device_assignment: Some(ids.to_vec()),
            env_option_overrides: BTreeMap::new(),
        }
    }

    /// Overrides the XLA option `name` with `value`.
    pub fn with_override(mut self, name: impl Into<String>, value: OptionOverride) -> Self {
        self.env_option_overrides.insert(name.into(), value);
        self
    }

    /// Serializes the options as a `CompileOptionsProto`.
    pub fn encode(&self) -> Vec<u8> {
        let mut build = Vec::new();
        put_varint_field(&mut build, BUILD_OPTIONS_DEVICE_ORDINAL, self.device_ordinal);
        put_varint_field(&mut build, BUILD_OPTIONS_NUM_REPLICAS, self.num_replicas);
        put_varint_field(&mut build, BUILD_OPTIONS_NUM_PARTITIONS, self.num_partitions);
        if let Some(ids) = &self.device_assignment {
            // One computation (partition), holding the device of each replica.
            let mut packed = Vec::new();
            for &id in ids {
                put_varint(&mut packed, id as u64);
            }
            let mut computation = Vec::new();
            put_len_field(&mut computation, COMPUTATION_REPLICA_DEVICE_IDS, &packed);
            let mut assignment = Vec::new();
            put_varint_field(&mut assignment, ASSIGNMENT_REPLICA_COUNT, ids.len() as i64);
            put_varint_field(&mut assignment, ASSIGNMENT_COMPUTATION_COUNT, 1);
            put_len_field(&mut assignment, ASSIGNMENT_COMPUTATION_DEVICES, &computation);
            put_len_field(&mut build, BUILD_OPTIONS_DEVICE_ASSIGNMENT, &assignment);
        }
        let mut out = Vec::new();
        put_len_field(&mut out, COMPILE_OPTIONS_EXECUTABLE_BUILD_OPTIONS, &build);
        // In name order (a BTreeMap), so that equal options give equal bytes
        // and equal compilation-cache keys.
        for (name, value) in &self.env_option_overrides {
            let mut proto = Vec::new();
            match value {
                OptionOverride::String(text) => {
                    put_len_field(&mut proto, OVERRIDE_STRING, text.as_bytes());
                }
                // A oneof member is written even when it is false or zero.
                OptionOverride::Bool(flag) => {
                    put_varint_field(&mut proto, OVERRIDE_BOOL, i64::from(*flag));
                }
                OptionOverride::Int(int) => put_varint_field(&mut proto, OVERRIDE_INT, *int),
                OptionOverride::Double(double) => {
                    put_tag(&mut proto, OVERRIDE_DOUBLE, WIRE_I64);
                    proto.extend_from_slice(&double.to_le_bytes());
                }
            }
            let mut entry = Vec::new();
            put_len_field(&mut entry, MAP_KEY, name.as_bytes());
            put_len_field(&mut entry, MAP_VALUE, &proto);
            put_len_field(&mut out, COMPILE_OPTIONS_ENV_OPTION_OVERRIDES, &entry);
        }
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
    fn device_assignment_follows_the_replica_count() {
        let encoded = CompileOptions::on_devices(&[0, 1, 3, 2]).encode();
        let plain = CompileOptions::replicated(4).encode();
        // The build options grow by the assignment: tag 0x4a (field 9, LEN),
        // its length, replica count 4, one computation, and its device ids.
        let assignment =
            [0x4a, 0x0c, 0x08, 0x04, 0x10, 0x01, 0x1a, 0x06, 0x0a, 0x04, 0x00, 0x01, 0x03, 0x02];
        assert_eq!(encoded[0], 0x1a);
        assert_eq!(usize::from(encoded[1]), plain.len() - 2 + assignment.len());
        assert_eq!(encoded[2..plain.len()], plain[2..]);
        assert_eq!(encoded[plain.len()..], assignment);
    }

    #[test]
    fn option_overrides_follow_the_build_options_in_name_order() {
        let plain = CompileOptions::single_device().encode();
        let options = CompileOptions::single_device()
            .with_override("xla_tpu_autofdo", OptionOverride::Bool(false))
            .with_override("xla_jf_program_hbm_alignment_in_kib", OptionOverride::Int(1))
            .with_override("m", OptionOverride::String("SAFE".into()))
            .with_override("d", OptionOverride::Double(0.5))
            .with_override("z", OptionOverride::Int(-1));
        let encoded = options.encode();
        assert_eq!(encoded[..plain.len()], plain);
        let entry = |name: &str, value: &[u8]| {
            let mut entry = vec![0x0a, name.len() as u8];
            entry.extend_from_slice(name.as_bytes());
            entry.extend_from_slice(&[0x12, value.len() as u8]);
            entry.extend_from_slice(value);
            let mut field = vec![0x3a, entry.len() as u8];
            field.extend(entry);
            field
        };
        let expected = [
            // d: double_field (4, fixed 64-bit) 0.5.
            entry("d", &[0x21, 0, 0, 0, 0, 0, 0, 0xe0, 0x3f]),
            // m: string_field (1).
            entry("m", b"\x0a\x04SAFE"),
            // int_field (3) 1.
            entry("xla_jf_program_hbm_alignment_in_kib", &[0x18, 0x01]),
            // bool_field (2) false: present, as a oneof member.
            entry("xla_tpu_autofdo", &[0x10, 0x00]),
            // int_field -1: ten bytes of two's complement.
            entry("z", &[0x18, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01]),
        ]
        .concat();
        assert_eq!(encoded[plain.len()..], expected);
        // Without overrides the bytes are those `single_device_encoding` pins.
        assert_eq!(OptionOverride::Double(f64::NAN), OptionOverride::Double(f64::NAN));
        assert_ne!(OptionOverride::Int(1), OptionOverride::Bool(true));
    }

    #[test]
    fn varint_multi_byte() {
        let mut out = Vec::new();
        put_varint(&mut out, 300);
        assert_eq!(out, [0xac, 0x02]);
    }
}
