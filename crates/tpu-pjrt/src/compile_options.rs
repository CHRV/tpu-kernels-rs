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
    /// The id of the device of each replica ([`crate::Device::id`]), or
    /// `None` for PJRT's default assignment.
    pub device_assignment: Option<Vec<i64>>,
}

// CompileOptionsProto.executable_build_options.
const COMPILE_OPTIONS_EXECUTABLE_BUILD_OPTIONS: u32 = 3;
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
const WIRE_LEN: u32 = 2;

impl CompileOptions {
    /// Options for a program running on one device.
    ///
    /// libtpu rejects empty options (`replica_count=0`), so replicas and
    /// partitions are always set explicitly.
    pub fn single_device() -> Self {
        Self { num_replicas: 1, num_partitions: 1, device_ordinal: -1, device_assignment: None }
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
        }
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
    fn varint_multi_byte() {
        let mut out = Vec::new();
        put_varint(&mut out, 300);
        assert_eq!(out, [0xac, 0x02]);
    }
}
